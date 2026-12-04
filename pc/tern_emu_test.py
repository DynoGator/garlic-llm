"""The 27B's kernels as compiled for the console (gfx701), run in pc/gcn_emu.py against numpy: the binary itself.

pc/tern_pc_test.py checks the OpenCL source on the PC's GPU, where the inline assembly is replaced by plain C; here
the console's own code runs (v_bfi_b32, v_mad_i32_i24, the LDS offsets, the barrier and every s_waitcnt), with
loads that complete only when the code waits for them. Small matrices (one or two groups): exact integer sums with
scales and dx 1, split-K, and the SWAR kernels. The "_x" / "_p*" variants also against the kernel the engine uses
(twin_of): y as uint32 with random 4-bit scales and dx, the 27B's K, the engine's split and uneven parts.

Run: python tern_emu_test.py [--only=regex] [--twins [--long]] [--asm=file.s]   (default: build/tern/tern_test.s, from tern_isa.py)
"""

import re
import sys
import time
from pathlib import Path

import numpy as np

import gcn_emu as emu
import tern
import tern_isa

ROOT = Path(__file__).resolve().parent.parent
ONLY = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--only=")), "")
ASM = Path(next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--asm=")), ROOT / "build" / "tern" / "tern_test.s"))
FAILS = []


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        FAILS.append(name)


def lut_case(asm, name, rng, M=None, K=None, split=1):
    info = tern_isa.parse_name(name)
    nt, waves, rpl = info["nt"], info["waves"], info["rpl"]
    E, cbw = tern_isa.FMT[info["fmt"]][:2]
    rows = 64 * waves * rpl
    M = M or rows + 37
    K = K or (512 if nt == 1 else 256) * (2 if split > 1 else 1)
    pats = tern.codebook_half_example(rng) if E == 64 else tern.patterns_t7()
    codes = rng.integers(0, E, (M, K // 4))
    if E == 64:
        codes[:5, :32], codes[5:10, :32] = 1, 2      # the extreme patterns: the 16-bit fields' largest sums
    trits = tern.weights_from_codes(codes, pats)
    x8 = rng.integers(-127, 128, (nt, K)).astype(np.int8)
    x8[:, :128] = 127
    exact = tern.ref_int(trits, x8).sum(axis=2)
    nb, ntiles = K // 128, (M + 63) // 64
    mem = emu.Memory(32 << 20)
    k = emu.parse_kernel(asm, name)
    put = lambda arr: (lambda a: (mem.write(a, arr), a)[1])(mem.alloc(np.asarray(arr).nbytes))
    a_codes = put(tern.pack_tl4(codes, E, cbw, skew=info.get("skew", True)))
    if info["sc"] == 8:
        a_sc = put(np.ones((ntiles, nb, 64), np.uint8))
    elif info["sc"] == 4:                              # nibbles 15 = multiplier 1
        a_sc = put(np.full((ntiles, nb // 2, 64), 0xFF, np.uint8))
    else:
        a_sc = put(tern.pack_scales_tl4(np.ones((M, nb), np.float16)))
    a_srow = put(np.concatenate([np.ones(ntiles * 64, np.float32), tern.scale_table_example()]))
    a_pat = put(pats.astype(np.int32))
    a_x8 = put(x8.astype(np.float32) if info.get("af") else tern.pack_x8(x8))   # float kernels: x as floats
    a_dx = put(np.ones(nt * nb, np.float32))
    a_y = mem.alloc(split * nt * M * 4)
    groups = (ntiles * 64 + rows - 1) // rows * split
    t = time.time()
    counts = emu.run(k, mem, groups, 64 * waves,
                     emu.pack_args("ppppppuuuuuup", a_codes, a_sc, a_pat, a_x8, a_dx, a_y, K, M, ntiles, split, M, 0,
                                   a_srow))
    y = mem.read(a_y, split * nt * M).reshape(split, nt, M).sum(axis=0)
    ok = np.array_equal(y.astype(np.int64), exact)
    check(f"{name} M={M} K={K} split {split}", ok,
          f"({sum(counts.values())} instructions, {time.time() - t:.1f} s)")
    return counts


def twin_of(name):
    """The kernel the engine uses for the same job: w8_r1, same format, tokens and scales."""
    p = name.split("_")
    return "_".join(p[:3] + ["w8", "r1"] + [x for x in p[5:] if x not in ("x", "p", "pg", "pdg")])


def twin_case(asm, name, rng, M, K, splits):
    """name and twin_of(name) on the same random data (4-bit or fp16 scales, random dx): y bit for bit."""
    info, ref = tern_isa.parse_name(name), twin_of(name)
    nt = info["nt"]
    E, cbw = tern_isa.FMT[info["fmt"]][:2]
    pats = tern.codebook_example(rng) if E == 64 else tern.patterns_t7()
    codes = rng.integers(0, E, (M, K // 4), dtype=np.int32)
    x8 = rng.integers(-127, 128, (nt, K)).astype(np.int8)
    nb, ntiles = K // 128, (M + 63) // 64
    sc = (np.abs(rng.standard_normal((M, nb))) * 0.02 + 1e-3).astype(np.float16)
    if info["sc"] == 4:
        scb, srow = tern.pack_scales_u4(sc, tern.scale_table_example())
    else:
        scb, srow = tern.pack_scales_tl4(sc), np.zeros(4, np.float32)
    dx = (np.abs(rng.standard_normal((nt, nb))) * 0.05 + 1e-3).astype(np.float32)
    mem = emu.Memory(64 << 20)
    put = lambda arr: (lambda a: (mem.write(a, arr), a)[1])(mem.alloc(max(np.asarray(arr).nbytes, 4)))
    a_codes, a_sc, a_pat = put(tern.pack_tl4(codes, E, cbw, skew=True)), put(scb), put(pats.astype(np.int32))
    a_x8, a_dx, a_srow = put(tern.pack_x8(x8)), put(dx), put(srow)
    y0 = rng.standard_normal((nt, M)).astype(np.float32)
    kern = {n: emu.parse_kernel(asm, n) for n in (name, ref)}

    def run(n, split, acc):
        i = tern_isa.parse_name(n)
        rows = 64 * i["waves"] * i["rpl"]
        a_y = put(y0 if acc else np.zeros(split * nt * M, np.float32))
        emu.run(kern[n], mem, (ntiles * 64 + rows - 1) // rows * split, 64 * i["waves"],
                emu.pack_args("ppppppuuuuuup", a_codes, a_sc, a_pat, a_x8, a_dx, a_y, K, M, ntiles, split, M, acc,
                              a_srow))
        return mem.read(a_y, split * nt * M).view(np.uint32).copy()   # the partials themselves, before any sum

    for split, acc in [(sp, 0) for sp in splits] + [(1, 1)]:
        t = time.time()
        a, b = run(name, split, acc), run(ref, split, acc)
        diff = int((a != b).sum())
        check(f"{name} = {ref} M={M} K={K} split {split}{' acc' if acc else ''}", diff == 0,
              f"({diff} of {a.size} differ; {time.time() - t:.0f} s)")


def swar_case(asm, name, rng, M=200, K=512, split=1):
    info = tern_isa.parse_name(name)
    nt, waves = info["nt"], info["waves"]
    trits = rng.integers(-1, 2, (M, K)).astype(np.int8)
    x8 = rng.integers(-127, 128, (nt, K)).astype(np.int8)
    exact = tern.ref_int(trits, x8).sum(axis=2)
    nb = K // 128
    xs = x8.astype(np.int64).reshape(nt, nb, 128).sum(axis=2).astype(np.int32)
    wq, scw = tern.pack_t2s(trits, np.ones((M, nb), np.float16))
    mem = emu.Memory(32 << 20)
    k = emu.parse_kernel(asm, name)
    put = lambda arr: (lambda a: (mem.write(a, arr), a)[1])(mem.alloc(np.asarray(arr).nbytes))
    a_w, a_sc, a_x8 = put(wq), put(scw), put(tern.pack_x8(x8))
    a_dx, a_xs = put(np.ones(nt * nb, np.float32)), put(xs)
    a_y = mem.alloc(split * nt * M * 4)
    t = time.time()
    emu.run(k, mem, (M + 127) // 128 * split, 64 * waves,
            emu.pack_args("ppppppuuuuu", a_w, a_sc, a_x8, a_dx, a_xs, a_y, K, M, split, M, 0))
    y = mem.read(a_y, split * nt * M).reshape(split, nt, M).sum(axis=0)
    check(f"{name} M={M} K={K} split {split}", np.array_equal(y.astype(np.int64), exact), f"({time.time() - t:.1f} s)")


def main():
    if not ASM.exists():
        sys.exit(f"{ASM} missing: run tern_isa.py first")
    asm = ASM.read_text()
    rng = np.random.default_rng(99)
    names = [n for n in tern_isa.kernels(asm) if n.startswith(("tmv_", "tsw_")) and re.search(ONLY, n)]
    for name in sorted(names):
        try:
            if name.startswith("tmv_"):
                lut_case(asm, name, rng)
                lut_case(asm, name, rng, split=2)
                if tern_isa.parse_name(name).get("var") and "--twins" in sys.argv:
                    nt = tern_isa.parse_name(name)["nt"]
                    twin_case(asm, name, rng, M=600, K=5120, splits=(1, 4))       # 4: the engine's split here
                    twin_case(asm, name, rng, M=300, K=6144, splits=(3,))         # uneven parts
                    twin_case(asm, name, rng, M=300, K=1536, splits=(4,) if nt == 1 else (7,))   # empty parts
                    if "--long" in sys.argv:
                        twin_case(asm, name, rng, M=300, K=17408, splits=(1, 8))
            else:
                swar_case(asm, name, rng)
                swar_case(asm, name, rng, split=2)
        except emu.EmuError as e:
            check(name, False, f"(emulator: {e})")
    print(f"\n{len(FAILS)} failures" + (": " + ", ".join(FAILS) if FAILS else ""))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
