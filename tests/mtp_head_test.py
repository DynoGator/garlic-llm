"""The 27B's MTP head as the engine loads it, against the cloud's reference: the export (trits, 4-bit scale codes,
row maxima, tables, signs, norms) packed by pc/convert_27b.py (mtp_plan, mtp_make: the 13 records of
chat/engine_spec27.inc, eh_proj as two matrices with the signs folded into their norms), read back with pc/ref_27b.py
and run on the reference cases: the head's output for every position of three texts (first step), and the chained
second step. They were computed in float32 with the export's own weights, so the packed head must give the same
numbers but for float rounding.

Needs the export (not in the repository: ~135 MB) in a folder with
  mtp_head_gptq_t13s4.npz, mtp_ref.npz   the head and its reference cases
  signs_gguf.npy                         the GGUF's prism.hadamard.sign_values (float32 [28672]: 5120 | 6144 | 17408)
Run: python tests/mtp_head_test.py FOLDER   (or GARLIC_MTP_REF=FOLDER; skipped without the folder or one of the files)
"""
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pc"))
import convert_27b as cv  # noqa: E402
import ref_27b  # noqa: E402

folder = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("GARLIC_MTP_REF")
need = [Path(folder or ".") / n for n in ("mtp_head_gptq_t13s4.npz", "mtp_ref.npz", "signs_gguf.npy")]
if not folder or not all(p.exists() for p in need):
    print("mtp_head_test: skipped (no folder with the export given)")
    sys.exit(0)
try:
    cv.tern_module()
except ImportError:
    print("mtp_head_test: skipped (pc/tern.py not found)")
    sys.exit(0)

z = np.load(need[0], allow_pickle=True)
ref = np.load(need[1], allow_pickle=True)
signs = np.load(need[2]).astype(np.float32)
# Ternary Bonsai 2.5 27B's shape (the GGUF's header)
s = SimpleNamespace(hidden=5120, inter=17408, n_heads=24, n_kv=4, head_dim=256, n_layers=64, signs=signs,
                    full=lambda i: i % 4 == 3)
lay = cv.LAYOUTS["tl4t13s4"]()
recs, end = cv.mtp_plan(s, lay, 0)
fails = 0


def check(ok, what):
    global fails
    print(("  ok   " if ok else "  FAIL ") + what, flush=True)
    fails += not ok


with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
    path = Path(td) / "head.bin"
    with open(path, "wb") as f:
        for r in recs:
            f.seek(r.off)
            b = cv.mtp_make(r, z, s, lay)
            assert len(b) == r.size, (r.name, len(b), r.size)
            f.write(b)
        f.truncate(end)
    print(f"head: {len(recs)} records, {end / 2**20:.1f} MiB")
    check([r.name for r in recs] == ["mtp." + n for n in cv.MTP_NAMES] and end < 90 << 20, "13 records, under 90 MiB")
    m = ref_27b.Model27.__new__(ref_27b.Model27)
    m.recs = [(r.off, r.size, r.rows, r.cols, r.scales, r.fmt) for r in recs]
    m.w, m.override, m.mtp0 = np.memmap(path, np.uint8, "r"), {}, 0
    m.hidden, m.inter, m.n_heads, m.n_kv, m.head_dim = s.hidden, s.inter, s.n_heads, s.n_kv, s.head_dim
    m.eps, m.theta, m.rope_dim, m.had_block = 1e-6, 1.0e7, 64, 1024
    m.signs = {5120: signs[:5120], 6144: signs[5120:11264], 17408: signs[11264:]}
    # the packed matrices are the export's weights: trits and scales read back
    for name, src, rows in (("wo", "blk.64.attn_output.weight", None), ("wdown", "blk.64.ffn_down.weight", None)):
        i = cv.MTP_NAMES.index(name)
        t, d = lay.weights(m.raw(i), recs[i].rows, recs[i].cols)
        same = np.array_equal(t, z[src + ".trits"]) and np.allclose(d, z[src + ".scales"], rtol=2e-6, atol=0)
        check(same, f"{name}: the export's trits, and its scales within 2e-6")
    worst = 0.0
    for c in range(3):
        P = f"case{c}."
        if P + "h" not in ref.files:
            break
        h, emb, want = ref[P + "h"].astype(np.float32), ref[P + "emb"].astype(np.float32), ref[P + "h_out"]
        out, k, v = ref_27b.head_forward(m, emb, h)
        e1 = float(np.abs(out - want).max() / np.abs(want).max())
        cos = float((out * want).sum() / np.sqrt((out * out).sum() * (want * want).sum()))
        want2 = ref[P + "out2_post"]
        out2 = ref_27b.head_chain(m, ref[P + "emb2"].astype(np.float32), want[:len(want2)].astype(np.float32), k, v)
        e2 = float(np.abs(out2 - want2).max() / np.abs(want2).max())
        worst = max(worst, e1, e2)
        check(e1 < 2e-3 and e2 < 2e-3 and cos > 0.999999,
              f"case {c} ({ref[P + 'kind']}): {len(h)} positions, first step within {e1:.1e} of the largest value, "
              f"chained step within {e2:.1e}")
    m.w._mmap.close()
print(f"mtp_head_test: {'ok' if not fails else str(fails) + ' failed'} (largest difference {worst:.1e})")
sys.exit(1 if fails else 0)
