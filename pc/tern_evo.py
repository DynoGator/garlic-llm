"""A search over the hottest ternary kernels' machine code: make variants, keep only the bit-exact ones.

Variants of a target kernel (default: tmv_cb6_n1_w8_r1 and tmv_t13_n1_w8_r1, the one-token matrix in the
codebook and the exact format, and tmv_cb6_n3_w8_r2 and tmv_t13_n3_w8_r2, the three-token verification):
  1. compiler: each LLVM machine scheduler (-mllvm -misched=...) x an occupancy target for the register allocator
     (amdgpu_waves_per_eu through T_KATTR in tern.h);
  2. assembly: random reorderings of the vector-ALU instructions that write only vector registers, inside each
     run of such instructions, keeping every register dependency: nothing moves past a memory instruction, an
     s_waitcnt, a scalar instruction or one that writes a scalar register (so the waits stay right and no
     scalar-register hazard of gfx7 appears, which the emulator would not see).
Each variant is run in pc/gcn_emu.py on a few matrices (exact integer sums, split-K, loads that land only at their
s_waitcnt) and dropped at the first wrong bit. Survivors are written to build/tern/evo/<kernel>/<variant>.s and .o
with a manifest (static counts per weight, VGPRs, waves per SIMD), ready to be timed on the console.
Which one is fastest only the console can say.

Run: python tern_evo.py [--targets=k1,k2] [--shuffles=8] [--seed=1]
"""

import json
import random
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

import gcn_emu as emu
import tern_emu_test
import tern_isa

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "build" / "tern" / "evo"
TARGETS = next((a.split("=", 1)[1].split(",") for a in sys.argv if a.startswith("--targets=")),
               ["tmv_cb6_n1_w8_r1", "tmv_t13_n1_w8_r1", "tmv_cb6_n3_w8_r2", "tmv_t13_n3_w8_r2"])
SHUFFLES = int(next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--shuffles=")), 8))
SEED = int(next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--seed=")), 1))
SCHEDULERS = ["", "gcn-max-ilp", "gcn-iterative-minreg", "gcn-iterative-ilp",
              "gcn-iterative-max-occupancy-experimental", "ilpmax", "ilpmin", "converge"]
WAVES_PER_EU = [None, 2, 4]


def macro_args(name):
    i = tern_isa.parse_name(name)
    E, cbw = tern_isa.FMT[i["fmt"]][:2]
    return (f"TERN_MVS({name}, {cbw}, {E}, {i['nt']}, {i['waves']}, {i['rpl']}, {int(i['db'])}, {int(i['skew'])}, "
            f"{i['sc']})")


def compile_variant(name, sched, wpe, folder):
    folder.mkdir(parents=True, exist_ok=True)
    tag = f"{sched or 'default'}_wpe{wpe or 0}"
    src = folder / f"{tag}.cl"
    attr = f"#define T_KATTR , amdgpu_waves_per_eu({wpe}, {wpe})\n" if wpe else ""
    src.write_text(f"{attr}#include \"tern.h\"\n{macro_args(name)}\n", encoding="utf-8")
    flags = tern_isa.CLANG + [f"-I{ROOT / 'shaders'}"] + (["-mllvm", f"-misched={sched}"] if sched else [])
    s = folder / f"{tag}.s"
    subprocess.run(flags + ["-S", str(src), "-o", str(s)], check=True, capture_output=True)
    return tag, s.read_text()


def assemble(asm_text, path):
    path.with_suffix(".s").write_text(asm_text)
    subprocess.run([str(tern_isa.ZIG), "clang", "-x", "assembler", "-target", "amdgcn-amd-amdhsa", "-mcpu=bonaire",
                    "-c", str(path.with_suffix(".s")), "-o", str(path.with_suffix(".o"))], check=True)


def verify(asm_text, name):
    """Bit-exact in the emulator on three cases; False at the first difference or emulator error."""
    tern_emu_test.FAILS.clear()
    rng = np.random.default_rng(1234)
    info = tern_isa.parse_name(name)
    rows = 64 * info["waves"] * info["rpl"]
    try:
        tern_emu_test.lut_case(asm_text, name, rng)
        tern_emu_test.lut_case(asm_text, name, rng, split=2)
        tern_emu_test.lut_case(asm_text, name, rng, M=2 * rows - 5, K=(1024 if info["nt"] == 1 else 512))
    except emu.EmuError as e:
        print(f"    emulator: {e}")
        return False
    return not tern_emu_test.FAILS


def stats(asm_text, name):
    ks = tern_isa.kernels(asm_text)
    lines, meta = ks[name]
    tot, wcount, _ = tern_isa.per_chunk(name, lines)
    info = tern_isa.parse_name(name)
    _, _, wps = tern_isa.waves_per_simd(meta["next_free_vgpr"], meta["next_free_sgpr"],
                                        meta["group_segment_fixed_size"], info["waves"])
    return dict(vgpr=meta["next_free_vgpr"], sgpr=meta["next_free_sgpr"], waves_per_simd=wps,
                valu_per_w=tot["valu"] * 64 / wcount, lds_per_w=tot["lds"] * 64 / wcount,
                salu_per_w=tot["salu"] * 64 / wcount, waits_per_chunk=tot["ctrl"])


# ---- assembly reordering ---------------------------------------------------------------------------------------

def regs_of(tok):
    """Register names a token touches ('v[4:7]' -> v4..v7; vcc, exec, scc, m0 as themselves)."""
    tok = tok.strip("|-")
    r = emu.reg_range(tok)
    if r:
        return {f"{r[0]}{i}" for i in range(r[1], r[1] + r[2])}
    if tok in ("vcc", "vcc_lo", "vcc_hi"):
        return {"vcc"}
    if tok in ("exec", "exec_lo", "exec_hi"):
        return {"exec"}
    if tok == "m0":
        return {"m0"}
    return set()


def effects(text):
    """(reads, writes) of a VALU instruction (None for anything else)."""
    inst = emu.parse_inst(text)
    op, a = inst.op, inst.args
    if not op.startswith("v_"):
        return None
    b = inst.base
    reads, writes = {"exec"}, set()
    if b in ("v_add_i32", "v_sub_i32", "v_subrev_i32", "v_addc_u32", "v_subb_u32", "v_subbrev_u32",
             "v_mad_u64_u32"):
        writes |= regs_of(a[0]) | regs_of(a[1])
        for t in a[2:]:
            reads |= regs_of(t)
    elif b.startswith("v_cmp"):
        writes |= regs_of(a[0]) if inst.enc == "e64" else {"vcc"}
        for t in a[1:]:
            reads |= regs_of(t)
    elif b in ("v_readfirstlane_b32", "v_readlane_b32", "v_writelane_b32"):
        return None
    else:
        writes |= regs_of(a[0])
        for t in a[1:]:
            reads |= regs_of(t)
        if b == "v_mac_f32":
            reads |= regs_of(a[0])
        if b == "v_cndmask_b32" and inst.enc == "e32":
            reads.add("vcc")
    # only instructions that write vector registers move: one that writes a scalar register (VCC, a carry, a
    # compare) can make a hardware hazard with a later memory or lane instruction, which the emulator does not model
    if any(not r.startswith("v") for r in writes):
        return None
    return reads, writes


def shuffle_valu(asm_text, name, rng):
    """Reorder the VALU instructions of the kernel at random inside runs of VALU-only code (between memory
    instructions, waits, scalar instructions, labels), respecting read/write dependencies."""
    start = asm_text.index(f"\n{name}:") + 1
    end = asm_text.index(".Lfunc_end", start)
    body = asm_text[start:end].split("\n")
    out, run = [], []

    def flush():
        if len(run) > 1:
            n = len(run)
            eff = [effects(t) for _, t in run]
            deps = [set() for _ in range(n)]
            for j in range(n):
                rj, wj = eff[j]
                for i in range(j):
                    ri, wi = eff[i]
                    if (wi & rj) or (wi & wj) or (ri & wj):
                        deps[j].add(i)
            done, order = set(), []
            while len(order) < n:
                ready = [j for j in range(n) if j not in done and deps[j] <= done]
                j = rng.choice(ready)
                done.add(j)
                order.append(j)
            out.extend(run[j][0] for j in order)
        else:
            out.extend(ln for ln, _ in run)
        run.clear()

    for ln in body:
        code = ln.split(";")[0].strip()
        if not code and run:
            continue                    # a comment inside a run (the inline assembly's markers): dropped
        if code and not code.startswith(".") and not code.endswith(":") and effects(code) is not None:
            run.append((ln, code))
        else:
            flush()
            out.append(ln)
    flush()
    return asm_text[:start] + "\n".join(out) + asm_text[end:]


def main():
    random.seed(SEED)
    manifest = {}
    for name in TARGETS:
        folder = OUT / name
        print(f"\n== {name} ==")
        survivors = []
        for sched in SCHEDULERS:
            for wpe in WAVES_PER_EU:
                try:
                    tag, asm = compile_variant(name, sched, wpe, folder / "src")
                except subprocess.CalledProcessError as e:
                    print(f"  {sched or 'default'} wpe {wpe}: does not compile ({e.stderr.decode()[:80]})")
                    continue
                st = stats(asm, name)
                if any(tern_isa.forbidden([ln.split(';')[0].strip() for ln in tern_isa.kernels(asm)[name][0]
                                           if ln.split(';')[0].strip()])):
                    print(f"  {tag}: forbidden instructions, dropped")
                    continue
                ok = verify(asm, name)
                print(f"  {tag:48s} vgpr {st['vgpr']:3d}  {st['waves_per_simd']:.1f} w/simd  "
                      f"VALU/w {st['valu_per_w']:.3f}  {'bit-exact' if ok else 'WRONG: dropped'}")
                if ok:
                    survivors.append((tag, asm, st))
        # keep one per distinct code
        uniq = {}
        for tag, asm, st in survivors:
            body = "\n".join(tern_isa.kernels(asm)[name][0])
            uniq.setdefault(body, (tag, asm, st))
        survivors = list(uniq.values())
        print(f"  {len(survivors)} distinct compiler variants")
        # assembly shuffles of the default build (and of the one with the fewest VALU per weight)
        # the default build, and the one with the fewest waits a chunk (the longest runs of loads before a wait)
        bases = [survivors[0]]
        fewest = min(survivors, key=lambda t: (t[2]["waits_per_chunk"], t[2]["vgpr"]))
        if fewest[0] != bases[0][0]:
            bases.append(fewest)
        rng = random.Random(SEED)
        for bi, (btag, basm, _) in enumerate(bases):
            for k in range(SHUFFLES):
                asm = shuffle_valu(basm, name, rng)
                tag = f"{btag}_shuffle{k}"
                ok = verify(asm, name)
                st = stats(asm, name)
                print(f"  {tag:48s} {'bit-exact' if ok else 'WRONG: dropped'}")
                if ok:
                    survivors.append((tag, asm, st))
        entries = []
        for tag, asm, st in survivors:
            path = folder / tag
            assemble(asm, path)
            entries.append(dict(variant=tag, s=str(path.with_suffix(".s")), o=str(path.with_suffix(".o")), **st))
        manifest[name] = entries
        print(f"  {len(entries)} bit-exact variants in {folder}")
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"\nmanifest: {OUT / 'manifest.json'}")


if __name__ == "__main__":
    main()
