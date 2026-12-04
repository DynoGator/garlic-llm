"""ISA statistics of the 27B's ternary kernels for the PS4's GPU (gfx701), and an estimate of their time.

Compiles shaders/tern_test.cl with the flags Garlic uses for its kernels (pc/gpu.py CLANG) to assembly, and per
kernel reports:
  - VGPRs, SGPRs, LDS bytes, scratch bytes (must be 0), waves per SIMD (VGPR, SGPR and LDS limits), code bytes;
  - forbidden instructions: FLAT, ds_*_b128, scratch (they hang or corrupt on this GPU);
  - the instructions one wave executes per chunk of columns, by class (VALU, SALU, LDS, VMEM, SMEM), from LLVM's own
    loop annotations: the chunk loop's blocks once, the table-build loop E / waves times; and per weight;
then, for the 27B's matrix shapes, an estimate of each matrix's time: the larger of the bandwidth time (bytes at
BW_GBS), the VALU time (wave-instructions / (18 CUs x 0.8 GHz)) and the LDS time (2 cycles per wave LDS op: the
tables are laid out without bank conflicts), plus DISPATCH_US. BW_GBS is what Garlic's q4i already reaches; "with
margin" divides by EFFICIENCY for what these kernels do and q4i does not (a barrier per chunk, the table builds,
the last group's tail).

Run: python tern_isa.py [--asm-out=folder] [--json=file]
"""

import json
import math
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHADERS = ROOT / "shaders"
ZIG = Path(os.environ.get("GARLIC_TOOLCHAIN") or ROOT / "toolchain") / "zig" / "zig.exe"   # (a worktree without one)
CLANG = [str(ZIG), "clang", "-x", "cl", "-cl-std=CL1.2", "-cl-no-stdinc", "-target", "amdgcn-amd-amdhsa",
         "-mcpu=bonaire", "-nogpulib", "-O3", "-ffast-math",
         "-Xclang", "-target-feature", "-Xclang", "-flat-for-global",
         "-Xclang", "-target-feature", "-Xclang", "-enable-ds128"]

# the PS4's GPU (Liverpool, base model)
CUS, CLOCK_GHZ = 18, 0.8
BW_GBS = 130.0          # what Garlic's q4i kernels reach (121-137 GB/s of 176)
DISPATCH_US = 5.0       # a small dispatch with the flush between dispatches (quant_x8: 5.4 us measured)
EFFICIENCY = 0.8        # a 20 % margin over the ideal

# formats: (patterns E, code bits CBW, bits a weight without the scale)
FMT = {"cb6": (64, 6, 1.5), "t7": (81, 7, 1.75), "t13": (81, 13, 1.625)}

# The 27B (Qwen3.8-27B shape): per token, (name, rows, cols, count per token)
SHAPES = [
    ("mlp gate+up", 34816, 5120, 64),
    ("mlp down", 5120, 17408, 64),
    ("deltanet in (qkvz+b+a)", 16512, 5120, 48),   # 16480 rows padded to 64
    ("deltanet out", 5120, 6144, 48),
    ("attention qkv (+gate)", 14336, 5120, 16),
    ("attention o", 5120, 6144, 16),
    ("lm_head", 248320, 5120, 1),
]


def compile_asm(out):
    src = SHADERS / "tern_test.cl"
    subprocess.run(CLANG + [f"-I{SHADERS}", "-S", str(src), "-o", str(out)], check=True)
    subprocess.run(CLANG + [f"-I{SHADERS}", "-c", str(src), "-o", str(out.with_suffix(".o"))], check=True)
    return out.read_text()


def code_sizes(obj):
    """Kernel code bytes from the ELF symbol table (st_size of each function symbol)."""
    data = obj.read_bytes()
    shoff, = struct.unpack_from("<Q", data, 0x28)
    entsize, num, strndx = struct.unpack_from("<HHH", data, 0x3A)
    secs = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * entsize) for i in range(num)]
    sizes = {}
    for sec in secs:
        if sec[1] != 2:                                   # SHT_SYMTAB
            continue
        strtab = secs[sec[6]][4]
        for off in range(sec[4], sec[4] + sec[5], 24):
            name_off, info, other, shndx, value, size = struct.unpack_from("<IBBHQQ", data, off)
            if name_off and (info & 15) == 2:             # STT_FUNC
                end = data.index(bytes(1), strtab + name_off)
                sizes[data[strtab + name_off: end].decode()] = size
    return sizes


def kernels(asm):
    """{name: (body lines, metadata dict)}"""
    out = {}
    for m in re.finditer(r"^([A-Za-z_0-9]+):\s+; @\1\n(.*?)^\.Lfunc_end\d+:", asm, re.S | re.M):
        name, body = m.group(1), m.group(2)
        meta = {}
        km = re.search(r"\.amdhsa_kernel " + name + r"\n(.*?)\.end_amdhsa_kernel", asm, re.S)
        for key in ("group_segment_fixed_size", "private_segment_fixed_size", "next_free_vgpr", "next_free_sgpr"):
            v = re.search(r"\.amdhsa_" + key + r" (\d+)", km.group(1))
            meta[key] = int(v.group(1))
        meta["code_bytes"] = 0
        out[name] = (body.splitlines(), meta)
    return out


def classify(op):
    if op.startswith("v_"):
        return "valu"
    if op.startswith("ds_"):
        return "lds"
    if op.startswith(("buffer_", "tbuffer_")):
        return "vmem"
    if op.startswith(("s_load", "s_buffer_load")):
        return "smem"
    if op in ("s_waitcnt", "s_barrier", "s_nop", "s_endpgm") or op.startswith(("s_cbranch", "s_branch")):
        return "ctrl"
    if op.startswith("s_"):
        return "salu"
    return "other"


def depth_blocks(lines):
    """Instructions grouped by loop depth, from LLVM's own block comments ("in Loop: ... Depth=n", "Loop Header:
    Depth=n"): [(depth, [ops])]. A block starts at a .LBB label or a "; %bb.N:" comment."""
    out, ops, depth = [], [], 0
    for ln in lines:
        raw = ln.strip()
        if re.match(r"^(\.LBB\d+_\d+:|; %bb\.\d+:)", raw):
            if ops:
                out.append((depth, ops))
            ops = []
            m = re.search(r"Depth=(\d+)", raw)
            depth = int(m.group(1)) if m else 0
            continue
        s = raw.split(";")[0].strip()
        if not s:
            m = re.search(r"Depth=(\d+)", raw)            # "; =>  This Inner Loop Header: Depth=2" under a label
            if m and not ops:
                depth = max(depth, int(m.group(1)))
            continue
        if s.startswith(".") or s.endswith(":"):
            continue
        ops.append(s)
    if ops:
        out.append((depth, ops))
    return out


def counts(ops):
    c = {"valu": 0, "salu": 0, "lds": 0, "vmem": 0, "smem": 0, "ctrl": 0, "other": 0, "lds_read": 0, "lds_write": 0}
    for s in ops:
        op = s.split()[0]
        k = classify(op)
        c[k] += 1
        if k == "lds":
            c["lds_read" if "read" in op else "lds_write"] += 1
    return c


def add(a, b, f=1.0):
    for k in b:
        a[k] = a.get(k, 0) + f * b[k]


def forbidden(ops):
    bad = []
    for s in ops:
        op = s.split()[0]
        if op.startswith("flat_") or ("_b128" in op and op.startswith("ds_")) or op.startswith("scratch_"):
            bad.append(op)
        if op.startswith("buffer_"):     # scratch: not addr64, and the wave's offset in a scalar register
            toks = s.replace(",", " ").split()
            if len(toks) > 4 and re.match(r"^s\d+$", toks[4]) and "addr64" not in toks:
                bad.append(op + " (scratch)")
    return bad


def waves_per_simd(vgpr, sgpr, lds, wg_waves):
    v = 256 // (math.ceil(vgpr / 4) * 4)
    s = 512 // (math.ceil((sgpr + 2) / 8) * 8)          # + VCC
    by_regs = min(10, v, s)
    wgs_by_lds = 65536 // lds if lds else 99
    wgs_by_regs = (by_regs * 4) // wg_waves                # whole groups that fit in a CU (4 SIMDs)
    wgs = min(wgs_by_lds, wgs_by_regs, 40 // wg_waves)
    return by_regs, wgs, wgs * wg_waves / 4.0


def parse_name(name):
    p = name.split("_")
    if p[0] == "tsw":
        return dict(kind="swar", nt=int(p[1][1:]), waves=int(p[2][1:]), rpl=2, db=False)
    if p[0] == "tmv":
        # "_x": TERN_MVSX; "_p" / "_pg" (canonical tables by sums) / "_pdg" (two buffers): TERN_MVP
        return dict(kind="lut", fmt=p[1], nt=int(p[2][1:]), waves=int(p[3][1:]), rpl=int(p[4][1:]),
                    db="db" in p or "pdg" in p, skew="ns" not in p, sc=8 if "s8" in p else 4 if "s4" in p else 16,
                    af="f" in p, var=next((v for v in ("x", "p", "pg", "pdg") if v in p), ""))
    return dict(kind=p[0])


def per_chunk(name, lines):
    """One wave's dynamic counts per chunk (lut: depth-1 blocks once, the depth-2 build loop E / waves times) or per
    block (swar: its depth-1 loop), and the weights they cover."""
    info = parse_name(name)
    db = depth_blocks(lines)
    total = {}
    if info["kind"] == "lut":
        E = FMT[info["fmt"]][0]
        trips = E / info["waves"]
        for depth, ops in db:
            if depth >= 1:
                add(total, counts(ops), trips if depth >= 2 else 1.0)
        for k in total:
            total[k] /= 2 if info["db"] else 1
        cols = (4 if info["nt"] == 1 and not info["af"] else 2) * 128
        return total, cols * 64 * info["rpl"], info
    if info["kind"] == "swar":
        for depth, ops in db:           # the block loop (depth 1) and its 4 runs of 32 columns (depth 2)
            if depth >= 1:
                add(total, counts(ops), 4.0 if depth >= 2 else 1.0)
        return total, 128 * 128, info
    return None, None, info


def matrix_time(info, stats, rows, cols, bpw):
    """Seconds for one (rows x cols) matrix: (ideal, bw time, valu time, lds time)."""
    weights = rows * cols
    nbytes = weights * bpw / 8 + rows * cols / 128 * {8: 1, 4: 0.5}.get(info.get("sc"), 2) + info["nt"] * cols * 1.25
    t_bw = nbytes / (BW_GBS * 1e9)
    per_w = stats["per_weight"]
    t_valu = weights * per_w["valu"] / (CUS * CLOCK_GHZ * 1e9)      # wave-instructions / (CUs x clock)
    t_lds = weights * per_w["lds"] * 2 / (CUS * CLOCK_GHZ * 1e9)
    return max(t_bw, t_valu, t_lds) + DISPATCH_US * 1e-6, t_bw, t_valu, t_lds


def main():
    outdir = Path(next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--asm-out=")), ROOT / "build" / "tern"))
    outdir.mkdir(parents=True, exist_ok=True)
    asm = compile_asm(outdir / "tern_test.s")
    ks = kernels(asm)
    for name, size in code_sizes(outdir / "tern_test.o").items():
        if name in ks:
            ks[name][1]["code_bytes"] = size
    report = {}
    print(f"{'kernel':24s} {'vgpr':>4s} {'sgpr':>4s} {'lds':>6s} {'scr':>3s} {'w/simd':>6s} {'code':>6s} "
          f"{'VALU/w':>7s} {'LDS/w':>6s} {'SALU/w':>6s} {'VMEM/w':>7s}  forbidden")
    for name, (lines, meta) in sorted(ks.items()):
        info = parse_name(name)
        ops = [ln.split(";")[0].strip() for ln in lines]
        ops = [o for o in ops if o and not o.startswith(".") and not o.endswith(":")]
        bad = forbidden(ops)
        # a group that needs every VGPR of a CU never starts on the PS4 (the system keeps something resident):
        # 16 waves with 64 VGPRs hung its GPU (1/12), 60 ran; 8 waves with 64 and 62 976 B of LDS ran
        if math.ceil(info.get("waves", 4) / 4) * math.ceil(meta["next_free_vgpr"] / 4) * 4 >= 256:
            bad = bad + ["whole-CU"]
        wg_waves = info.get("waves", 4)
        by_regs, wgs, wps = waves_per_simd(meta["next_free_vgpr"], meta["next_free_sgpr"],
                                           meta["group_segment_fixed_size"], wg_waves)
        tot, wcount, _ = per_chunk(name, lines)
        row = dict(meta, waves_per_simd_regs=by_regs, groups_per_cu=wgs, waves_per_simd=wps, forbidden=bad)
        head = (f"{name:24s} {meta['next_free_vgpr']:4d} {meta['next_free_sgpr']:4d} "
                f"{meta['group_segment_fixed_size']:6d} {meta['private_segment_fixed_size']:3d} {wps:6.1f} "
                f"{meta['code_bytes']:6d}")
        if tot:
            row["per_chunk"] = tot
            row["weights_per_chunk"] = wcount
            row["per_weight"] = {k: v / wcount for k, v in tot.items()}         # wave-instructions per weight
            pw = row["per_weight"]
            print(f"{head} {pw['valu'] * 64:7.3f} {pw['lds'] * 64:6.3f} {pw['salu'] * 64:6.3f} "
                  f"{pw['vmem'] * 64:7.4f}  {' '.join(sorted(set(bad))) or '-'}")
        else:
            print(f"{head} {'':7s} {'':6s} {'':6s} {'':7s}  {' '.join(sorted(set(bad))) or '-'}")
        report[name] = row
    print("\n(per weight: lane-operations = wave-instructions x 64 / weights; LDS/w = LDS lane-ops per weight)")

    # ---- estimates for the 27B ----------------------------------------------------------------------------------
    bpw = {"cb6": 1.5, "t7": 1.75, "t13": 1.625, "swar": 2.0}
    print(f"\nEstimate per matrix (BW {BW_GBS:.0f} GB/s, {CUS} CUs at {CLOCK_GHZ} GHz, +{DISPATCH_US:.0f} us a dispatch; "
          f"with margin = ideal / {EFFICIENCY}):")
    best = {}
    for fmt in ("cb6", "t7", "t13", "swar"):
        for nt in (1, 2, 3):
            cands = [(n, r) for n, r in report.items() if "per_weight" in r and not r["forbidden"] and
                     parse_name(n).get("skew", True) and parse_name(n).get("sc", 16) == 16 and
                     not parse_name(n).get("af") and
                     r["private_segment_fixed_size"] == 0 and parse_name(n)["nt"] == nt and
                     (parse_name(n).get("fmt") == fmt if fmt != "swar" else parse_name(n)["kind"] == "swar")]
            if not cands:
                continue
            tok_ms, bw_ms = 0.0, 0.0
            lines = []
            for sname, rows, cols, count in SHAPES:
                times = [(matrix_time(parse_name(n), r, rows, cols, bpw[fmt]), n) for n, r in cands]
                (t, tbw, tv, tl), n = min(times)
                lines.append(f"    {sname:24s} {rows:6d} x {cols:5d}: {t * 1e3:7.3f} ms  (bw {tbw * 1e3:.3f}, "
                             f"valu {tv * 1e3:.3f}, lds {tl * 1e3:.3f}; {n})  x{count}")
                tok_ms += t * 1e3 * count
                bw_ms += tbw * 1e3 * count
            best[(fmt, nt)] = dict(ideal_ms=tok_ms, real_ms=tok_ms / EFFICIENCY, bw_ms=bw_ms)
            print(f"  {fmt} {nt} token(s): matrices {tok_ms:.1f} ms a step ideal, {tok_ms / EFFICIENCY:.1f} with margin "
                  f"(bandwidth alone {bw_ms:.1f})")
            for ln in lines:
                print(ln)
    js = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--json=")), None)
    if js:
        Path(js).write_text(json.dumps({"kernels": report,
                                        "step_ms": {f"{a}_{b}": v for (a, b), v in best.items()}}, indent=1))


if __name__ == "__main__":
    main()
