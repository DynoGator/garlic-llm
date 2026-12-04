"""The 27B's ternary kernels (shaders/tern.h, every variant in shaders/tern_test.cl) on the PC's OpenCL device,
against the numpy references of pc/tern.py.

  tl4 lookup tables (cb6, t7) and SWAR (t2s), 1, 2 and 3 tokens:
    exact   scales 1 and dx 1: y must equal the sum of the integer products, bit for bit (the integer part);
    blocks  dx 1 on one block and 0 elsewhere: y = that block's integer product, for a few blocks;
    float   random scales and dx: against float64 (relative to the largest |y|);
    split   split-K (even and uneven) + tern_sum, and acc = 1 (y +=).
  twins: the "_x" / "_p*" variants (same arguments, grid and bits as the kernel the engine uses) against that kernel,
    y compared as uint32 with random scales and dx, at the 27B's K, the engine's split and others (uneven parts).
  had_q8 (rotation + int8): x8 and the block sums bit for bit against the same float32 steps in numpy (modes 0 and 1;
    mode 2's silu uses the device's exp, so a value on a rounding edge may move by one: counted), dx and the rotated
    vector against float64.

Variants wider than the device's work-group limit (16 waves = 1024 threads) are only compiled, not run.
Run: python tern_pc_test.py [--quick] [--only=substring]
"""

import sys
import time
from pathlib import Path

import numpy as np
import pyopencl as cl

import tern

ROOT = Path(__file__).resolve().parent.parent
SHADERS = ROOT / "shaders"
QUICK = "--quick" in sys.argv
ONLY = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--only=")), "")
mf = cl.mem_flags
FAILS = []


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {name} {detail}")
    if not ok:
        FAILS.append(name)


def source():
    """tern_test.cl with tern.h pasted in (the folder's name has a space: no -I)."""
    return (SHADERS / "tern_test.cl").read_text(encoding="utf-8").replace(
        '#include "tern.h"', (SHADERS / "tern.h").read_text(encoding="utf-8"))


def kernel_names(src):
    """tmv_* / tsw_* names the macros in tern_test.cl make."""
    names = []
    for f, nt_list in (("cb6", (1, 2, 3)), ("t7", (1, 2, 3)), ("t13", (1, 2, 3))):
        for nt in nt_list:
            for v in ("w4_r1", "w8_r1", "w16_r1", "w8_r2", "w8_r1_db", "w4_r2", "w8_r1_ns", "w8_r2_ns"):
                names.append(f"tmv_{f}_n{nt}_{v}")
            if f != "t7":
                names.append(f"tmv_{f}_n{nt}_w8_r1_s8")
            if f == "t13":
                names.append(f"tmv_{f}_n{nt}_w8_r1_s4")
                for v in ("f", "f_s8", "f_s4"):
                    names.append(f"tmv_{f}_n{nt}_w8_r1_{v}")
                for v in TWIN_VARIANTS:
                    names.append(f"tmv_{f}_n{nt}_{v}")
    names.append("tmv_cb6_n1_w8_r1_x")
    for nt in (1, 2, 3):
        for w in (4, 8):
            names.append(f"tsw_n{nt}_w{w}")
    return [n for n in names if ONLY in n]


# the variants of the external review (tern.h TERN_MVSX, TERN_MVP): compared bit for bit with twin_of(name)
TWIN_VARIANTS = ("w8_r1_x_s4", "w8_r1_p_s4", "w8_r1_pg_s4", "w16_r1_pdg_s4", "w4_r1_pg_s4", "w8_r1_p")


def parse(name):
    p = name.split("_")
    if p[0] == "tsw":
        return dict(kind="swar", nt=int(p[1][1:]), waves=int(p[2][1:]))
    return dict(kind="lut", fmt=p[1], nt=int(p[2][1:]), waves=int(p[3][1:]), rpl=int(p[4][1:]),
                db="db" in p or "pdg" in p, sc=8 if "s8" in p else 4 if "s4" in p else 16, af="f" in p,
                twin=any(v in p for v in ("x", "p", "pg", "pdg")))


def twin_of(name):
    """The kernel the engine uses for the same job: w8_r1, same format, tokens and scales."""
    p = name.split("_")
    keep = [x for x in p[5:] if x not in ("x", "p", "pg", "pdg")]
    return "_".join(p[:3] + ["w8", "r1"] + keep)


def engine_split(M):
    """27b-motor's rule: split 1 with 36 groups or more, else min(8, ceil(36 / groups)) (groups of 512 rows)."""
    groups = (M + 511) // 512
    return 1 if groups >= 36 else min(8, -(-36 // groups))


class Dev:
    def __init__(self, src=None):
        plat = cl.get_platforms()
        devs = [d for p in plat for d in p.get_devices()]
        self.dev = next((d for d in devs if d.type & cl.device_type.GPU), devs[0])
        self.ctx = cl.Context([self.dev])
        self.q = cl.CommandQueue(self.ctx)
        t = time.time()
        self.prog = cl.Program(self.ctx, source() if src is None else src).build(
            options="-cl-std=CL1.2 -cl-fp32-correctly-rounded-divide-sqrt")
        print(f"{self.dev.name}: program built in {time.time() - t:.1f} s; work-group limit {self.dev.max_work_group_size}")

    def buf(self, a):
        a = np.ascontiguousarray(a)
        return cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=a if a.nbytes else np.zeros(4, np.uint8))

    def zeros(self, n, dtype=np.float32):
        return self.buf(np.zeros(max(n, 1), dtype))

    def read(self, b, n, dtype=np.float32):
        out = np.empty(n, dtype)
        cl.enqueue_copy(self.q, out, b)
        return out

    def run(self, name, groups, threads, *args):
        k = getattr(self.prog, name)
        k(self.q, (groups * threads,), (threads,), *args)
        self.q.finish()


U = np.uint32


def lut_case(d, name, M, K, rng, splits=(1,), half=False):
    info = parse(name)
    nt, waves, rpl = info["nt"], info["waves"], info["rpl"]
    E, cbw = {"cb6": (64, 6), "t7": (81, 7), "t13": (81, 13)}[info["fmt"]]
    if E == 64:
        pats = tern.codebook_half_example(rng) if half else tern.codebook_example(rng)
    else:
        pats = tern.patterns_t7()
    codes = rng.integers(0, E, (M, K // 4))
    if half:                                  # whole blocks of the extreme patterns: the 16-bit fields' largest sums
        codes[:5, :32], codes[5:10, :32] = 1, 2
    trits = tern.weights_from_codes(codes, pats)
    packed = tern.pack_tl4(codes, E, cbw, skew=not name.endswith("_ns"))
    nb, ntiles = K // 128, (M + 63) // 64
    x8 = rng.integers(-127, 128, (nt, K)).astype(np.int8)
    x8[:, :128] = 127                         # a block at the extremes (the 16-bit fields' largest sums)
    x8[:, 128:256] = -127
    I = tern.ref_int(trits, x8)               # [nt][M][nb]
    exact = I.sum(axis=2)
    # the float kernels take x as floats (integer values here: their sums are exact too)
    xin = x8.astype(np.float32) if info["af"] else tern.pack_x8(x8)
    bcodes, bpat, bx8 = d.buf(packed), d.buf(pats.astype(np.int32)), d.buf(xin)
    rows_per_group = 64 * waves * rpl
    groups_rows = (ntiles * 64 + rows_per_group - 1) // rows_per_group

    def run(scales, dx, split, acc=0, y0=None, srow=None):
        if info["sc"] == 8:
            if srow is None:                  # exact cases: bytes 1 times srow 1
                b8, srow = np.ones((ntiles, nb, 64), np.uint8), np.ones(ntiles * 64, np.float32)
            else:
                b8 = scales
            bsc, bsr = d.buf(b8), d.buf(srow)
        elif info["sc"] == 4:
            if srow is None:                  # exact cases: nibbles 15 (multiplier 1) times srow 1
                b4 = np.full((ntiles, nb // 2, 64), 0xFF, np.uint8)
                srow = np.concatenate([np.ones(ntiles * 64, np.float32), tern.scale_table_example()])
            else:
                b4 = scales
            bsc, bsr = d.buf(b4), d.buf(srow)
        else:
            bsc, bsr = d.buf(tern.pack_scales_tl4(scales)), d.buf(np.zeros(4, np.float32))
        bdx = d.buf(dx.astype(np.float32))
        pitch = M
        if split == 1:
            y = d.buf(y0.astype(np.float32)) if y0 is not None else d.zeros(nt * M)
            d.run(name, groups_rows * split, 64 * waves, bcodes, bsc, bpat, bx8, bdx, y, U(K), U(M), U(ntiles),
                  U(split), U(pitch), U(acc), bsr)
            return d.read(y, nt * M).reshape(nt, M)
        yp = d.zeros(split * nt * pitch)
        d.run(name, groups_rows * split, 64 * waves, bcodes, bsc, bpat, bx8, bdx, yp, U(K), U(M), U(ntiles),
              U(split), U(pitch), U(0), bsr)
        y = d.zeros(nt * M)
        d.run("tern_sum", (nt * M + 255) // 256, 256, yp, y, U(M), U(nt), U(split), U(pitch), U(0))
        return d.read(y, nt * M).reshape(nt, M)

    ones_s, ones_dx = np.ones((M, nb), np.float16), np.ones((nt, nb), np.float32)
    y = run(ones_s, ones_dx, 1)
    check(f"{name} exact M={M} K={K}", np.array_equal(y.astype(np.int64), exact),
          f"(max |y| {int(np.abs(exact).max())}, {int((y.astype(np.int64) != exact).sum())} differ)")
    for b in sorted({0, 1, nb // 2, nb - 1}) if not QUICK else (0,):
        dxb = np.zeros((nt, nb), np.float32)
        dxb[:, b] = 1
        if info["af"]:                        # the float kernels read no dx: x is zero outside block b instead
            xb = np.zeros((nt, K), np.float32)
            xb[:, 128 * b:128 * (b + 1)] = x8[:, 128 * b:128 * (b + 1)]
            cl.enqueue_copy(d.q, bx8, xb)
        y = run(ones_s, dxb, 1)
        check(f"{name} block {b}", np.array_equal(y.astype(np.int64), I[:, :, b]))
    if info["af"]:
        cl.enqueue_copy(d.q, bx8, x8.astype(np.float32))
    sc = (np.abs(rng.standard_normal((M, nb))) * 0.02 + 1e-3).astype(np.float16)
    dx = (np.abs(rng.standard_normal((nt, nb))) * 0.05 + 1e-3).astype(np.float32)
    if info["af"]:                            # float kernels: real-valued x, no dx
        xr = rng.standard_normal((nt, K)).astype(np.float32)
        cl.enqueue_copy(d.q, bx8, xr)
        I = np.einsum("rbk,nbk->nrb", trits.astype(np.float64).reshape(M, nb, 128),
                      xr.astype(np.float64).reshape(nt, nb, 128))
        dx = np.ones((nt, nb), np.float32)
    if info["sc"] == 8:
        b8, srow = tern.pack_scales_u8(sc)
        ref = tern.ref_y(I, tern.scales_from_u8(b8, srow, M).astype(np.float64), dx)
        y = run(b8, dx, 1, srow=srow)
    elif info["sc"] == 4:
        b4, srow = tern.pack_scales_u4(sc, tern.scale_table_example())
        ref = tern.ref_y(I, tern.scales_from_u4(b4, srow, M).astype(np.float64), dx)
        y = run(b4, dx, 1, srow=srow)
    else:
        ref = tern.ref_y(I, sc.astype(np.float64), dx)
        y = run(sc, dx, 1)
    err = np.abs(y - ref).max() / np.abs(ref).max()
    check(f"{name} float", err < 2e-6, f"(rel {err:.1e})")
    if info["af"]:
        cl.enqueue_copy(d.q, bx8, x8.astype(np.float32))      # back to the integer-valued x for the exact checks
    for split in splits:
        if split == 1:
            continue
        y = run(ones_s, ones_dx, split)
        check(f"{name} split {split}", np.array_equal(y.astype(np.int64), exact))
    y0 = rng.standard_normal((nt, M)).astype(np.float32)
    y = run(ones_s, ones_dx, 1, acc=1, y0=y0)
    check(f"{name} acc", np.array_equal(y, (y0.astype(np.float64) + exact).astype(np.float32)))


def lut_run(d, name, packed, pats, xin, sc_bytes, srow, dx, M, K, split, acc=0, y0=None):
    """One call (plus tern_sum when split > 1) of a tl4 kernel with 4-bit scales or fp16 scales (sc_bytes)."""
    info = parse(name)
    nt, rows = info["nt"], 64 * info["waves"] * info["rpl"]
    ntiles = (M + 63) // 64
    groups = (ntiles * 64 + rows - 1) // rows * split
    args = [d.buf(packed), d.buf(sc_bytes), d.buf(pats.astype(np.int32)), d.buf(xin), d.buf(dx.astype(np.float32))]
    tail = lambda sp, ac: [U(K), U(M), U(ntiles), U(sp), U(M), U(ac), d.buf(srow)]
    if split == 1:
        y = d.buf(y0.astype(np.float32)) if y0 is not None else d.zeros(nt * M)
        d.run(name, groups, 64 * info["waves"], *args, y, *tail(1, acc))
        return d.read(y, nt * M)
    yp = d.zeros(split * nt * M)
    d.run(name, groups, 64 * info["waves"], *args, yp, *tail(split, 0))
    y = d.zeros(nt * M)
    d.run("tern_sum", (nt * M + 255) // 256, 256, yp, y, U(M), U(nt), U(split), U(M), U(0))
    return d.read(y, nt * M)


def twin_case(d, name, M, K, rng, splits):
    """name against twin_of(name) on the same random data: y as uint32, for each split, and acc = 1."""
    info, ref = parse(name), twin_of(name)
    nt = info["nt"]
    E, cbw = {"cb6": (64, 6), "t13": (81, 13)}[info["fmt"]]
    pats = tern.codebook_example(rng) if E == 64 else tern.patterns_t7()
    codes = rng.integers(0, E, (M, K // 4), dtype=np.int32)
    packed = tern.pack_tl4(codes, E, cbw, skew=True)
    nb = K // 128
    x8 = rng.integers(-127, 128, (nt, K)).astype(np.int8)
    x8[:, :128] = 127
    sc = (np.abs(rng.standard_normal((M, nb))) * 0.02 + 1e-3).astype(np.float16)
    if info["sc"] == 4:
        scb, srow = tern.pack_scales_u4(sc, tern.scale_table_example())
    else:
        scb, srow = tern.pack_scales_tl4(sc), np.zeros(4, np.float32)
    dx = (np.abs(rng.standard_normal((nt, nb))) * 0.05 + 1e-3).astype(np.float32)
    xin = tern.pack_x8(x8)
    for split in splits:
        a = lut_run(d, name, packed, pats, xin, scb, srow, dx, M, K, split)
        b = lut_run(d, ref, packed, pats, xin, scb, srow, dx, M, K, split)
        diff = int((a.view(np.uint32) != b.view(np.uint32)).sum())
        check(f"{name} = {ref} M={M} K={K} split {split}", diff == 0, f"({diff} of {a.size} differ)" if diff else "")
    y0 = rng.standard_normal((nt, M)).astype(np.float32)
    a = lut_run(d, name, packed, pats, xin, scb, srow, dx, M, K, 1, acc=1, y0=y0)
    b = lut_run(d, ref, packed, pats, xin, scb, srow, dx, M, K, 1, acc=1, y0=y0)
    check(f"{name} = {ref} M={M} K={K} acc", np.array_equal(a.view(np.uint32), b.view(np.uint32)))


def swar_case(d, name, M, K, rng, splits=(1,)):
    info = parse(name)
    nt, waves = info["nt"], info["waves"]
    trits = rng.integers(-1, 2, (M, K)).astype(np.int8)
    nb, nt128 = K // 128, (M + 127) // 128
    x8 = rng.integers(-127, 128, (nt, K)).astype(np.int8)
    x8[:, :128] = 127
    I = tern.ref_int(trits, x8)
    exact = I.sum(axis=2)
    xs = x8.astype(np.int64).reshape(nt, nb, 128).sum(axis=2).astype(np.int32)
    bx8, bxs = d.buf(tern.pack_x8(x8)), d.buf(xs)

    def run(scales, dx, split):
        wq, scw = tern.pack_t2s(trits, scales)
        bw, bsc, bdx = d.buf(wq), d.buf(scw), d.buf(dx.astype(np.float32))
        if split == 1:
            y = d.zeros(nt * M)
            d.run(name, nt128, 64 * waves, bw, bsc, bx8, bdx, bxs, y, U(K), U(M), U(1), U(M), U(0))
            return d.read(y, nt * M).reshape(nt, M)
        yp = d.zeros(split * nt * M)
        d.run(name, nt128 * split, 64 * waves, bw, bsc, bx8, bdx, bxs, yp, U(K), U(M), U(split), U(M), U(0))
        y = d.zeros(nt * M)
        d.run("tern_sum", (nt * M + 255) // 256, 256, yp, y, U(M), U(nt), U(split), U(M), U(0))
        return d.read(y, nt * M).reshape(nt, M)

    y = run(np.ones((M, nb), np.float16), np.ones((nt, nb), np.float32), 1)
    check(f"{name} exact M={M} K={K}", np.array_equal(y.astype(np.int64), exact))
    sc = (np.abs(rng.standard_normal((M, nb))) * 0.02 + 1e-3).astype(np.float16)
    dx = (np.abs(rng.standard_normal((nt, nb))) * 0.05 + 1e-3).astype(np.float32)
    ref = tern.ref_y(I, sc.astype(np.float64), dx)
    y = run(sc, dx, 1)
    err = np.abs(y - ref).max() / np.abs(ref).max()
    check(f"{name} float", err < 2e-6, f"(rel {err:.1e})")
    for split in splits:
        if split > 1:
            y = run(np.ones((M, nb), np.float16), np.ones((nt, nb), np.float32), split)
            check(f"{name} split {split}", np.array_equal(y.astype(np.int64), exact))


def hadf_case(d, K, mode, rng):
    """had_f32 against the exact rotation (float64) of the same input."""
    signs = rng.choice([-1.0, 1.0], K)
    xin = rng.standard_t(3, (2, 2 * K if mode == 2 else K)).astype(np.float32)
    w = (1 + 0.1 * rng.standard_normal(K)).astype(np.float32)
    bx, bw, bs = d.buf(xin), d.buf(w), d.buf(tern.sign_bits(signs))
    bxr = d.zeros(2 * K)
    d.run("had_f32", K // 1024 * 2, 256, bx, bw, bs, None, bxr, U(K), U(mode), np.float32(1e-6), U(xin.shape[1]))
    xr = d.read(bxr, 2 * K).reshape(2, K)
    for c in range(2):
        f = xin[c][:K].astype(np.float64)
        if mode == 1:
            f = f / np.sqrt((f ** 2).mean() + 1e-6) * w
        elif mode == 2:
            f = f / (1 + np.exp(-f)) * xin[c][K:]
        ref = tern.rotate_ref(f, signs)
        err = np.abs(xr[c] - ref).max() / np.abs(ref).max()
        check(f"had_f32 K={K} mode {mode} [{c}]", err < 1e-5, f"(rel {err:.1e})")


def had_case(d, K, mode, use_perm, count, rng):
    signs = rng.choice([-1.0, 1.0], K)
    perm = rng.permutation(K).astype(np.uint32) if use_perm else None
    xin = rng.standard_t(3, (count, 2 * K if mode == 2 else K)).astype(np.float32)
    xin[:, 7] *= 40                                                   # an outlier channel
    w = (1 + 0.1 * rng.standard_normal(K)).astype(np.float32)
    nblk = K // 1024
    bx = d.buf(xin)
    bw = d.buf(w)
    bs = d.buf(tern.sign_bits(signs))
    bp = d.buf(perm) if use_perm else None
    bx8, bdx, bxs = d.zeros(count * K // 4, np.uint32), d.zeros(count * K // 128), d.zeros(count * K // 128, np.int32)
    d.run("had_q8", nblk * count, 256, bx, bw, bs, bp, bx8, bdx, bxs, U(K), U(mode), np.float32(1e-6),
          U(xin.shape[1]))
    x8 = d.read(bx8, count * K // 4, np.uint32).view(np.int8).reshape(count, K)
    dxg = d.read(bdx, count * K // 128).reshape(count, -1)
    xsg = d.read(bxs, count * K // 128, np.int32).reshape(count, -1)
    tag = f"had_q8 K={K} mode {mode}{' perm' if use_perm else ''} x{count}"
    for c in range(count):
        r8, rdx, rxs, rv = tern.had_q8_ref(xin[c], signs, perm, mode, w)
        diff = int((x8[c] != r8).sum())
        maxd = int(np.abs(x8[c].astype(int) - r8).max())
        sums_ok = np.array_equal(xsg[c], x8[c].astype(np.int64).reshape(-1, 128).sum(axis=1))
        dx_err = np.abs(dxg[c] - rdx).max() / np.abs(rdx).max()
        # the whole thing against the exact rotation of the (normalised) input
        f = xin[c][:K].astype(np.float64)
        jj = np.arange(K) if perm is None else perm
        if mode == 1:
            f = f / np.sqrt((f ** 2).mean() + 1e-6) * w
        elif mode == 2:
            g = xin[c][:K].astype(np.float64)
            f = g / (1 + np.exp(-g)) * xin[c][K:]
        full = tern.rotate_ref(f, signs, perm)
        back = x8[c].astype(np.float64) * np.repeat(dxg[c], 128)
        q_err = np.abs(back - full).max() / np.abs(full).max()
        exact_needed = mode != 2
        check(f"{tag} [{c}]", (diff == 0 if exact_needed else maxd <= 1) and sums_ok and dx_err < 1e-5 and q_err < 0.006,
              f"(x8 differ {diff}, max {maxd}; dx rel {dx_err:.1e}; int8 vs exact rotation {q_err:.4f} of max)")


def main():
    d = Dev()
    rng = np.random.default_rng(27)
    limit = d.dev.max_work_group_size
    names = kernel_names(None)
    print("\n== lookup tables (tl4) and SWAR ==")
    for name in names:
        info = parse(name)
        if 64 * info["waves"] > limit:
            print(f"  skip {name}: {64 * info['waves']} threads > {limit} on this device (compiled only)")
            continue
        if info["kind"] == "lut":
            rows = 64 * info["waves"] * info["rpl"]
            lut_case(d, name, M=rows + 37, K=1536, rng=rng, splits=(1, 2, 4))
            if info["twin"]:                  # the 27B's shapes (rows cut to a few groups), the engine's split
                for K in ((5120,) if QUICK else (5120, 6144, 17408)):
                    for M in (1061, 4578):    # the engine's split: 8 and 4
                        sp = engine_split(M)
                        twin_case(d, name, M, K, rng, splits=sorted({1, 2, 3, sp} if M < 2000 else {1, sp, 5}))
                # parts of one chunk and of none (more parts than chunks)
                twin_case(d, name, 700, 1536, rng, splits=(3, 4, 7) if info["nt"] == 1 else (6, 9))
            if not QUICK:
                lut_case(d, name, M=2 * rows + 64, K=5120, rng=rng, splits=(1, 3))
            if info["fmt"] == "cb6":          # a codebook in half units (values -2..2)
                lut_case(d, name, M=rows + 37, K=1536, rng=rng, splits=(1, 2), half=True)
        else:
            swar_case(d, name, M=200, K=1536, rng=rng, splits=(1, 2, 3))
            if not QUICK:
                swar_case(d, name, M=256, K=5120, rng=rng, splits=(1,))
    if not ONLY or "had" in ONLY:
        print("\n== had_q8 ==")
        for K in ((5120,) if QUICK else (5120, 6144, 17408)):
            for mode in (0, 1, 2):
                had_case(d, K, mode, use_perm=False, count=1 if mode else 2, rng=rng)
            had_case(d, K, 0, use_perm=True, count=1, rng=rng)
            for mode in (0, 1, 2):
                hadf_case(d, K, mode, rng)
    print(f"\n{len(FAILS)} failures" + (": " + ", ".join(FAILS[:20]) if FAILS else ""))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
