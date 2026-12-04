"""The 9B's attention at 64K (kernels64.bin: shaders/attn_tq.h built with TQ_BLOCKS 8) on a PC's OpenCL device,
against NumPy: tests/attn_tq_test.py's harness with eight cache blocks of 8192 positions and the attention's parts laid
out for 1024 blocks per head.

  - a real cache of 65536 positions (pc/turboquant.py), the 9B's shape (16 q heads, 4 kv heads);
  - the long-context kernels (attn_tq_rNhM + attn_merge_tq) and the ones they replace (attn_part_tq +
    attn_combine_tq) at positions in every block past 32K, at the blocks' edges and at the context's end, for 1 to 3
    rows (generation's verification) and for a prompt's batch of 32 rows;
  - the plan of chat/engine_attn.inc at 72 and 144 waves: every row's chunks within the 1024 slots, 256 chunks at most.
All must match a float64 reference of the same quantized cache within float rounding. The rounding of a float sum grows
with the keys summed: with heads aimed at one key the kernels of before reach 3.5e-5 at 64K (2.6e-5 at 32K,
attn_tq_test.py), so the bound here is TOL, and the long-context kernels must be no further than the old ones' reach.

Run: python tests/attn64_9b_test.py      (needs pyopencl and an OpenCL device; prints a skip otherwise)
"""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import attn_tq_test as t  # noqa: E402

tq = t.tq
D = t.D
TOL = 5e-5


def main():
    try:
        import pyopencl as cl
    except ImportError:
        print("SKIP: pyopencl is not installed")
        return 0
    t.NBLK = 8
    t.MAXB = t.NBLK * t.SEQ // t.ATT_BLOCK
    t.PRELUDE = t.PRELUDE.replace('#include "attn_tq.h"', '#define TQ_BLOCKS 8\n#include "attn_tq.h"')
    try:
        dv = t.Dev(cl)
    except Exception as ex:
        if "Program" in type(ex).__name__ or "build" in str(ex).lower():
            raise
        print("SKIP: no OpenCL device:", ex)
        return 0
    print("device:", dv.dev.name)
    try:   # the marker of an 8-block set is there, the 4-block one is not
        cl.Kernel(dv.prg, "tq_blocks8")
        has8 = True
    except Exception:
        has8 = False
    try:
        cl.Kernel(dv.prg, "tq_blocks4")
        has4 = True
    except Exception:
        has4 = False
    t.ok(has8 and not has4, "tq_blocks8 in the set built with TQ_BLOCKS 8, and no tq_blocks4")

    rng = np.random.default_rng(64)
    n_heads, n_kv, nmax = 16, 4, 65536
    parts = [t.make_cache(rng, 8192, n_kv) for _ in range(nmax // 8192)]   # (a block at a time: less memory)
    ik, sk, iv, sv = (np.concatenate([p[i] for p in parts]) for i in range(4))
    del parts
    kbuf, vbuf, split = t.pack_blocks(ik, sk, iv, sv, n_kv)
    kb, vb = dv.buf(kbuf), dv.buf(vbuf)
    del kbuf, vbuf
    scale = 1.0 / math.sqrt(D)
    part = dv.zeros(n_heads * t.MAXB * (D + 2) * 4)
    gq = n_heads // n_kv

    cases = [(pos, nrows) for pos in (0, 8191, 32764, 32767, 32768, 40000, 40959, 40960, 49151, 49152, 57343, 57344,
                                      59500, 65533) for nrows in (1, 2, 3) if pos + nrows <= nmax]
    cases += [(65535, 1), (65534, 2), (60000, 32), (65504, 32), (33000, 16)]
    worst_new = worst_old = 0.0
    for pos, nrows in cases:
        q = rng.standard_normal((nrows, n_heads, D)).astype(np.float32) * 1.3
        for r in range(nrows):
            for h in range(0, n_heads, 3):   # (some heads aimed at one key, near and far: a sharp softmax)
                p_t = int(rng.integers(0, pos + r + 1))
                kvec = tq.CODEBOOKS[4][ik[p_t, h // gq]] * sk[p_t, h // gq]
                q[r, h] += 6.0 * kvec / (np.linalg.norm(kvec) + 1e-9) * math.sqrt(D) / 4
        ref = t.reference(q, ik, sk, iv, sv, pos, n_heads, n_kv, scale)
        qbuf = dv.buf(q)
        line = f"rows {nrows:2d} pos {pos:5d}:"
        for waves in (72, 144):
            out = dv.zeros(nrows * n_heads * D * 4)
            tpc, nch = t.run_new(dv, qbuf, kb, vb, split, part, out, pos, nrows, n_heads, n_kv, scale, target=waves)
            new = dv.read(out, (nrows, n_heads, D))
            en = t.rel_err(new, ref)
            worst_new = max(worst_new, en)
            line += f"  {waves} waves: tpc {tpc:3d} nch {nch:3d} err {en:.2e}"
            t.ok(nrows * nch <= t.MAXB and nch <= 256, f"the plan fits the parts' slots ({line})")
            t.ok(np.all(np.isfinite(new)) and en < TOL, f"long-context kernels within rounding of the reference ({line})")
        if nrows <= 3:   # the kernels of before, a row at a time (the engine's fallback)
            out = dv.zeros(nrows * n_heads * D * 4)
            t.run_old(dv, qbuf, kb, vb, split, part, out, pos, nrows, n_heads, n_kv, scale)
            old = dv.read(out, (nrows, n_heads, D))
            eo = t.rel_err(old, ref)
            worst_old = max(worst_old, eo)
            line += f"  old {eo:.2e}"
            t.ok(np.all(np.isfinite(old)) and eo < TOL, f"attn_part_tq + attn_combine_tq at 64K ({line})")
            t.ok(en <= max(3 * eo, 2e-6), f"long-context kernels no further from the reference than the old ones ({line})")
        print(line)
    print(f"worst relative error: long-context {worst_new:.2e}, old {worst_old:.2e}")
    print(f"{t.checks - t.fails} / {t.checks} checks passed")
    return 1 if t.fails else 0


if __name__ == "__main__":
    sys.exit(main())
