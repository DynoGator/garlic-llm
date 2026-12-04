"""The coarse lm_head kernels (shaders/tern.h section 5: t1_planes, t1_mv_*, t1_topk) on the PC's OpenCL device and,
compiled for the console, in pc/gcn_emu.py, against numpy:
  t1_planes  the bit planes and the sum bit for bit (dx all 1: xq = x8 exactly; random dx: against the same float32
             steps in numpy, rounding edges counted);
  t1_mv      exact integer scores (alpha 1, sg 1), and random alphas against float64;
  t1_topk    two passes (groups over the scores, then one group over the candidates) = numpy's best k, ties by index.
Then the estimate for the 27B: memory per row and time per token for D = 5120, 2560, 1024 columns kept.

Run: python t1_test.py [--no-emu]
"""

import sys
from pathlib import Path

import numpy as np

import gcn_emu as emu
import tern
import tern_isa
import tern_pc_test as T

ROOT = Path(__file__).resolve().parent.parent
U = np.uint32
FAILS = []


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        FAILS.append(name)


class PcBackend:
    def __init__(self):
        self.d = T.Dev()

    def put(self, arr):
        return self.d.buf(np.ascontiguousarray(arr))

    def zeros(self, n, dtype=np.float32):
        return self.d.zeros(n, dtype)

    def run(self, name, groups, threads, spec, *args):
        conv = [(a if k == "p" else (U(a) if k == "u" else np.float32(a))) for k, a in zip(spec, args)]
        self.d.run(name, groups, threads, *conv)

    def read(self, b, n, dtype=np.float32):
        return self.d.read(b, n, dtype)


class EmuBackend:
    def __init__(self, asm):
        self.asm, self.mem, self.ks = asm, emu.Memory(96 << 20), {}

    def put(self, arr):
        a = np.ascontiguousarray(arr)
        addr = self.mem.alloc(a.nbytes)
        self.mem.write(addr, a)
        return addr

    def zeros(self, n, dtype=np.float32):
        return self.put(np.zeros(max(n, 1), dtype))

    def run(self, name, groups, threads, spec, *args):
        if name not in self.ks:
            self.ks[name] = emu.parse_kernel(self.asm, name)
        vals = [(a if a is not None else 0) for a in args]
        emu.run(self.ks[name], self.mem, groups, threads, emu.pack_args(spec, *vals))

    def read(self, addr, n, dtype=np.float32):
        return self.mem.read(addr, n, dtype)


def case(be, tag, rng, M, D, np_, mv="t1_mv_p8_w4", waves=4, k=8, exact=True):
    nb = D // 128
    x8 = rng.integers(-127, 128, D).astype(np.int8)
    dx = np.ones(nb, np.float32) if exact else (np.abs(rng.standard_normal(nb)) * 0.1 + 0.01).astype(np.float32)
    bits = rng.integers(0, 2, (M, D))
    alpha = np.ones(M, np.float16) if exact else (np.abs(rng.standard_normal(M)) * 0.05 + 0.01).astype(np.float16)
    words, a16 = tern.pack_t1(bits, alpha)
    ntiles = (M + 63) // 64
    # t1_planes
    bx8, bdx = be.put(tern.pack_x8(x8)), be.put(dx)
    bpl, bpi = be.zeros(D // 32 * np_, np.uint32), be.zeros(2)
    be.run("t1_planes", 1, 256, "ppppuu", bx8, bdx, bpl, bpi, D, np_)
    pl = be.read(bpl, D // 32 * np_, np.uint32)
    pinfo = be.read(bpi, 2)
    q, sg, qsum = tern.t1_planes_ref(x8, dx, D, np_)
    want_pl = tern.planes_words(q, np_)
    nd = int((pl != want_pl).sum())
    check(f"{tag} t1_planes np={np_} D={D}", (nd == 0 if exact else nd <= 4) and abs(pinfo[0] - sg) <= 1e-6 * sg and
          (pinfo[1] == qsum or not exact), f"({nd} plane words differ, sum {pinfo[1]:.0f} vs {qsum})")
    # t1_mv on the GPU's own planes
    xq = q if nd == 0 else None
    if xq is None:      # rebuild xq from the GPU's planes
        u = np.zeros(D, np.int64)
        P = pl.reshape(D // 32, np_)
        for b in range(np_):
            u |= (((P[:, b:b + 1].astype(np.int64) >> np.arange(32)) & 1).reshape(-1)) << b
        xq = np.where(u >= (1 << (np_ - 1)), u - (1 << np_), u)
    s = 2 * bits - 1
    exact_int = s.astype(np.int64) @ xq
    bw, ba, bsc = be.put(words), be.put(a16), be.zeros(M)
    be.run(mv, (ntiles + waves - 1) // waves, 64 * waves, "pppppuuu", bw, ba, bpl, bpi, bsc, D, M, ntiles)
    sc = be.read(bsc, M)
    if exact:                 # alpha 1: the kernel's float is sg * (exact integer sum), one rounding
        want = np.float32(pinfo[0]) * exact_int.astype(np.float32)
        check(f"{tag} {mv} exact M={M} D={D}", np.array_equal(sc, want),
              f"(max |score| {int(np.abs(exact_int).max())}, sg {pinfo[0]:.3f})")
    else:
        ref = alpha.astype(np.float64) * pinfo[0] * exact_int
        err = np.abs(sc - ref).max() / np.abs(ref).max()
        check(f"{tag} {mv} float M={M} D={D}", err < 2e-6, f"(rel {err:.1e})")
    # t1_topk, two passes
    G = 8
    seg = (M + G - 1) // G
    bov, boi = be.zeros(G * k), be.zeros(G * k, np.uint32)
    be.run("t1_topk", G, 256, "ppuuuppp"[:7], bsc, None, M, seg, k, bov, boi)
    bfv, bfi = be.zeros(k), be.zeros(k, np.uint32)
    be.run("t1_topk", 1, 256, "ppuuupp", bov, boi, G * k, G * k, k, bfv, bfi)
    fv, fi = be.read(bfv, k), be.read(bfi, k, np.uint32)
    order = sorted(range(M), key=lambda i: (-float(sc[i]), i))[:k]
    check(f"{tag} t1_topk k={k} of {M}", list(fi) == order and np.array_equal(fv, sc[order]),
          f"(best {fv[0]:.1f} at {fi[0]})")


def select_case(be, tag, rng, n, maxc):
    """t1_select: the rows at or above thr - slack, any order, the count even past maxc."""
    sc = rng.standard_normal(n).astype(np.float32)
    thr, slack = np.float32(2.0), np.float32(0.25)
    want = np.nonzero(sc >= thr - slack)[0]
    bs, bt = be.put(sc), be.put(np.array([thr], np.float32))
    bc, bo = be.zeros(1, np.uint32), be.zeros(max(maxc, 1), np.uint32)
    be.run("t1_select", (n + 255) // 256, 256, "pupfppu", bs, n, bt, slack, bc, bo, maxc)
    cnt = int(be.read(bc, 1, np.uint32)[0])
    out = be.read(bo, max(maxc, 1), np.uint32)[:min(cnt, maxc)]
    ok = cnt == len(want) and (set(out.tolist()) == set(want.tolist()) if cnt <= maxc
                               else set(out.tolist()) <= set(want.tolist()) and len(set(out.tolist())) == maxc)
    check(f"{tag} t1_select n={n} maxc={maxc}", ok, f"({cnt} pass, {len(want)} expected)")


def estimate():
    rows_rare = 248320 - 76 * 1024
    print(f"\n== estimate: {rows_rare} rare rows of 5120, 130 GB/s, 18 CUs at 0.8 GHz ==")
    for D in (5120, 2560, 1024):
        per_row = D // 8 + 2
        mib = rows_rare * per_row / 2 ** 20
        for np_ in (8, 4):
            t_bw = rows_rare * per_row / 130e9
            t_valu = rows_rare * D * (np_ * 2 / 32) / 64 / (18 * 0.8e9)
            print(f"  D {D:4d}: {per_row:4d} B/row, {mib:6.1f} MiB; {np_} planes: read {t_bw * 1e3:.2f} ms, "
                  f"VALU {t_valu * 1e3:.2f} ms -> ~{max(t_bw, t_valu) * 1e3 + 0.01:.2f} ms + top-k")


def main():
    rng = np.random.default_rng(31)
    print("== PC (OpenCL) ==")
    pc = PcBackend()
    for exact in (True, False):
        case(pc, "pc", rng, 1000, 1024, 8, exact=exact)
        case(pc, "pc", rng, 777, 2560, 4, mv="t1_mv_p4_w4", exact=exact)
    case(pc, "pc", rng, 3000, 5120, 8, mv="t1_mv_p8_w8", waves=8, k=16)
    select_case(pc, "pc", rng, 100000, 4096)
    select_case(pc, "pc", rng, 100000, 100)
    if "--no-emu" not in sys.argv:
        print("\n== the console's code in the emulator ==")
        asm = (ROOT / "build" / "tern" / "tern_test.s").read_text()
        em = EmuBackend(asm)
        case(em, "emu", rng, 300, 512, 8, exact=True)
        case(em, "emu", rng, 200, 512, 4, mv="t1_mv_p4_w4", exact=True, k=4)
        case(em, "emu", rng, 300, 512, 8, exact=False, k=16)
        select_case(em, "emu", rng, 3000, 512)
        select_case(em, "emu", rng, 3000, 20)
    estimate()
    print(f"\n{len(FAILS)} failures" + (": " + ", ".join(FAILS) if FAILS else ""))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
