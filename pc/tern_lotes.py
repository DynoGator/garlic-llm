"""A study: the 27B's ternary product for 4, 6 and 8 tokens a dispatch (shaders/tern.h TERN_MVN, tern_lotes.cl).

Compiles shaders/tern_lotes.cl for the console's GPU and, per kernel:
  - registers, LDS bytes, forbidden instructions (pc/tern_isa.py's rules);
  - in the emulator (pc/gcn_emu.py): exact integer sums against numpy, and the instructions really executed per
    weight (two runs of different widths, so the kernel's start and end cancel);
  - the bits of every token's result against today's kernels for 1, 2 and 3 tokens on the same data.
Then a time model: per matrix shape, ms = a + b x (VALU per weight), fitted to the console's times of today's
1-token and 3-token kernels (pc/tern_twins_ps4.txt), checked on the 2-token pass, and what it gives for more tokens.

Run: python tern_lotes.py [--more] [--wide] [--no-emu] [--json=file]     (GARLIC_TOOLCHAIN = the folder with zig/, if not ./toolchain)
"""

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import gcn_emu as emu
import tern
import tern_isa

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "build" / "tern"
ZIG = Path(os.environ.get("GARLIC_TOOLCHAIN") or ROOT / "toolchain") / "zig" / "zig.exe"
CLANG = [str(ZIG)] + tern_isa.CLANG[1:]
E = 81

# The console's times (pc/tern_twins_ps4.txt, 1/12): ms per matrix with the "_x" kernels, 1 token and 3 tokens,
# and how many of each a token's pass has (the whole model: 64 layers, 16 with full attention). lm_head apart.
SHAPES = [  # name, rows, cols, count, ms n1 (_x), ms n3 (_x)
    ("mlp gate+up", 34816, 5120, 64, 0.378, 0.628),
    ("mlp down", 5120, 17408, 64, 0.269, 0.417),
    ("deltanet in", 16512, 5120, 48, 0.206, 0.322),
    ("deltanet out", 5120, 6144, 48, 0.107, 0.160),
    ("attention qkv", 14336, 5120, 16, 0.196, 0.317),
    ("attention o", 5120, 6144, 16, 0.108, 0.160),
]


def compile_asm(more):
    OUT.mkdir(parents=True, exist_ok=True)
    src, s = ROOT / "shaders" / "tern_lotes.cl", OUT / "tern_lotes.s"
    flags = CLANG + [f"-I{ROOT / 'shaders'}"] + (["-DTERN_LOTES_MORE"] if more else [])
    subprocess.run(flags + ["-S", str(src), "-o", str(s)], check=True)
    return s.read_text()


def info_of(name):
    p = name.split("_")
    cb = next((int(x[1:]) for x in p[5:] if x[0] == "c" and x[1:].isdigit()), 0)
    return dict(nt=int(p[2][1:]), waves=int(p[3][1:]), rpl=int(p[4][1:]), cb=cb)


def case_data(rng, nt, M, K, scales):
    codes = rng.integers(0, E, (M, K // 4), dtype=np.int32)
    x8 = rng.integers(-127, 128, (nt, K)).astype(np.int8)
    nb = K // 128
    if scales:
        sc = (np.abs(rng.standard_normal((M, nb))) * 0.02 + 1e-3).astype(np.float16)
        scb, srow = tern.pack_scales_u4(sc, tern.scale_table_example())
        dx = (np.abs(rng.standard_normal((nt, nb))) * 0.05 + 1e-3).astype(np.float32)
    else:   # scales and dx 1: the result is the exact integer sum
        ntiles = (M + 63) // 64
        scb = np.full((ntiles, nb // 2, 64), 0xFF, np.uint8)
        srow = np.concatenate([np.ones(ntiles * 64, np.float32), tern.scale_table_example()])
        dx = np.ones((nt, nb), np.float32)
    return codes, x8, scb, srow, dx


def run_kernel(asm, name, codes, x8, scb, srow, dx, split=1):
    """y [split][nt][M] as uint32 (the parts themselves), and the instruction counts."""
    i = info_of(name)
    nt, M, K = x8.shape[0], codes.shape[0], x8.shape[1]
    assert nt == i["nt"]
    ntiles, per = (M + 63) // 64, 64 * i["waves"] * i["rpl"]
    mem = emu.Memory(64 << 20)
    put = lambda arr: (lambda a: (mem.write(a, arr), a)[1])(mem.alloc(max(np.asarray(arr).nbytes, 4)))
    a_codes, a_sc, a_pat = put(tern.pack_tl4(codes, E, 13, skew=True)), put(scb), put(tern.patterns_t7().astype(np.int32))
    a_x8, a_dx, a_srow = put(tern.pack_x8(x8)), put(dx), put(srow)
    a_y = put(np.zeros(split * nt * M, np.float32))
    counts = emu.run(emu.parse_kernel(asm, name), mem, (ntiles * 64 + per - 1) // per * split, 64 * i["waves"],
                     emu.pack_args("ppppppuuuuuup", a_codes, a_sc, a_pat, a_x8, a_dx, a_y, K, M, ntiles, split, M, 0,
                                   a_srow))
    return mem.read(a_y, split * nt * M).view(np.uint32).reshape(split, nt, M).copy(), counts


def by_class(counts):
    c = {"valu": 0, "lds": 0, "salu": 0, "vmem": 0, "ctrl": 0}
    for op, n in counts.items():
        k = tern_isa.classify(op)
        c[k if k in c else "ctrl"] += n
    return c


def dynamic_per_weight(asm, name, rng):
    """Lane-operations per weight (one token's worth of weights: rows x columns), from two widths."""
    i = info_of(name)
    M = 64 * i["waves"] * i["rpl"]
    res = []
    for K in (512, 1024):
        d = case_data(rng, i["nt"], M, K, False)
        _, counts = run_kernel(asm, name, *d)
        res.append(by_class(counts))
    return {k: (res[1][k] - res[0][k]) * 64.0 / (512 * M) for k in res[0]}


def exact_case(asm, name, rng, split):
    i = info_of(name)
    M, K = 64 * i["waves"] * i["rpl"] + 37, 512 * (2 if split > 1 else 1)
    codes, x8, scb, srow, dx = case_data(rng, i["nt"], M, K, False)
    y, _ = run_kernel(asm, name, codes, x8, scb, srow, dx, split)
    want = tern.ref_int(tern.weights_from_codes(codes, tern.patterns_t7()), x8).sum(axis=2)
    return np.array_equal(y.view(np.float32).sum(axis=0).astype(np.int64), want)


def bits_case(asm, name, rng, M, K, split):
    """How many of the kernel's results differ in bits from today's kernels' for the same token (3 at a time, 2 at a
    time, one at a time): {3: n, 2: n, 1: n} out of nt x M x split values. One-token parts are other blocks when the
    split does not divide K / 512, so 1 is only compared with split 1."""
    nt = info_of(name)["nt"]
    codes, x8, scb, srow, dx = case_data(rng, nt, M, K, True)
    y, _ = run_kernel(asm, name, codes, x8, scb, srow, dx, split)
    out = {}
    for g in (3, 2, 1):
        if g == 1 and split > 1:
            continue
        ref = np.zeros_like(y)
        for t0 in range(0, nt, g):
            n = min(g, nt - t0)
            r, _ = run_kernel(asm, f"tmv_t13_n{n}_w8_r1_x_s4", codes, x8[t0:t0 + n], scb, srow, dx[t0:t0 + n], split)
            ref[:, t0:t0 + n] = r
        out[g] = int((ref != y).sum())
    return out, y.size


def main():
    more = "--more" in sys.argv
    asm = compile_asm(more)
    ks = {n: v for n, v in tern_isa.kernels(asm).items() if n.startswith("tmv_")}
    rng = np.random.default_rng(2712)
    rows = {}
    print(f"{'kernel':28s} {'tok':>3s} {'vgpr':>4s} {'sgpr':>4s} {'lds':>6s} {'scr':>3s} {'groups/CU':>9s}  forbidden")
    for name, (lines, meta) in sorted(ks.items(), key=lambda kv: (info_of(kv[0])["nt"], kv[0])):
        i = info_of(name)
        ops = [ln.split(";")[0].strip() for ln in lines]
        bad = tern_isa.forbidden([o for o in ops if o and not o.startswith(".") and not o.endswith(":")])
        vg, lds = meta["next_free_vgpr"], meta["group_segment_fixed_size"]
        if math.ceil(i["waves"] / 4) * math.ceil(vg / 4) * 4 >= 256:
            bad.append("whole-CU")
        if lds > 65536:
            bad.append("LDS>64K")
        _, wgs, _ = tern_isa.waves_per_simd(vg, meta["next_free_sgpr"], lds, i["waves"])
        rows[name] = dict(i, vgpr=vg, sgpr=meta["next_free_sgpr"], lds=lds, scratch=meta["private_segment_fixed_size"],
                          groups_per_cu=wgs, forbidden=sorted(set(bad)))
        print(f"{name:28s} {i['nt']:3d} {vg:4d} {meta['next_free_sgpr']:4d} {lds:6d} "
              f"{meta['private_segment_fixed_size']:3d} {wgs:9d}  {' '.join(sorted(set(bad))) or '-'}")
    if "--no-emu" in sys.argv:
        return
    fails = 0
    print("\nIn the emulator: exact sums; lane-operations per weight (one token's weights) and per token-weight")
    print(f"{'kernel':28s} {'exact':>6s} {'VALU/w':>7s} {'LDS/w':>6s} {'SALU/w':>7s} {'VALU/tok':>8s} {'LDS/tok':>7s}")
    for name, r in rows.items():
        if r["lds"] > 65536 or r["scratch"]:
            continue
        t = time.time()
        ok = exact_case(asm, name, rng, 1) and exact_case(asm, name, rng, 2)
        fails += not ok
        r["exact"] = bool(ok)
        r["per_weight"] = dynamic_per_weight(asm, name, rng)
        pw = r["per_weight"]
        print(f"{name:28s} {'ok' if ok else 'FAIL':>6s} {pw['valu']:7.3f} {pw['lds']:6.3f} {pw['salu']:7.3f} "
              f"{pw['valu'] / r['nt']:8.3f} {pw['lds'] / r['nt']:7.3f}   ({time.time() - t:.0f} s)", flush=True)
    print("\nBits against today's kernels on the same data (values that differ / values):")
    for name, r in rows.items():
        if not r["cb"] or r["lds"] > 65536 or r["scratch"]:
            continue
        r["bits"] = {}
        cases = ((300, 1024, 1), (300, 1536, 3))
        if "--wide" in sys.argv:   # the 27B's widths with the engine's splits (slow)
            cases += ((128, 5120, 1), (128, 5120, 2), (128, 5120, 4), (128, 6144, 4))
        for M, K, split in cases:
            d, n = bits_case(asm, name, rng, M, K, split)
            r["bits"][f"K{K}_split{split}"] = dict(differ=d, values=n)
            print(f"  {name:28s} K={K} split {split}: " +
                  ", ".join(f"vs {g} at a time {v}/{n}" for g, v in d.items()), flush=True)

    # ---- the time model ---------------------------------------------------------------------------------------------
    v1 = rows["tmv_t13_n1_w8_r1_x_s4"]["per_weight"]["valu"]
    v2 = rows["tmv_t13_n2_w8_r1_x_s4"]["per_weight"]["valu"]
    v3 = rows["tmv_t13_n3_w8_r1_x_s4"]["per_weight"]["valu"]
    print(f"\nTime model: per shape ms = a + b x VALU/w, from the console's 1-token ({v1:.3f}) and 3-token ({v3:.3f}) times")
    fit = [((m3 - m1) / (v3 - v1), m1 - (m3 - m1) / (v3 - v1) * v1) for *_, m1, m3 in SHAPES]
    pass_ms = lambda v: sum(cnt * (a + b * v) for (_, _, _, cnt, _, _), (b, a) in zip(SHAPES, fit))
    m1, m3 = pass_ms(v1), pass_ms(v3)
    print(f"  matrices a pass, measured: 1 token {m1:.1f} ms, 3 tokens {m3:.1f} ms; the model for 2 tokens: {pass_ms(v2):.1f} ms")
    model = {}
    print(f"  {'kernel':28s} {'ms a pass':>9s} {'ms a token':>10s} {'vs 3 today':>10s}")
    for name, r in rows.items():
        if "per_weight" not in r or r["forbidden"] or not r.get("exact"):
            continue
        ms = pass_ms(r["per_weight"]["valu"])
        model[name] = dict(pass_ms=ms, token_ms=ms / r["nt"])
        print(f"  {name:28s} {ms:9.1f} {ms / r['nt']:10.2f} {ms / r['nt'] / (m3 / 3) - 1:+10.1%}")
    js = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--json=")), None)
    if js:
        Path(js).write_text(json.dumps(dict(kernels=rows, model=model), indent=1))
    print(f"\n{fails} failures")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
