"""pc/variant_27b.py on the small model of tests/ref27_synthetic_test.py: another 27B on the built-in file's plan.

The built-in file here is made as the real one: tl4t13s4 with 4-bit scale tables, lm_head with a slot and its two
packs, int8 alpha and beta, the int8 DeltaNet state, 3-bit cache, a sliding window, a layer left out of the core and
put back in the extension, and an MTP head after it (random bytes: only copied).
1. From the same GGUF: the built-in file again, byte for byte, without the side files it was made with.
2. From a GGUF with other trits (two layer matrices, lm_head rows, embedding rows) and another norm, scales kept: the
   same bytes as a whole conversion of that GGUF with the side files, the built-in MTP head after them; --compare
   names exactly the records that changed.
3. With other scales in a matrix: its trits exact and its scales in the built-in table.
4. Refused: a built-in file of another length, a model.idx of another plan (as from a GGUF of another shape).
5. The command line: --check, and a folder pc/upload_model.py accepts as a 27B's.
6. The real chat/assets_27b/model.idx: the plan rebuilt from it gives it again, byte for byte (the model's shape taken
   from the index itself, so that no GGUF is needed).

Needs the tl4 packer (pc/tern.py). Run (from the repository's root): python tests/variant27_test.py
"""
import contextlib
import io
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "pc"))
import ref27_synthetic_test as syn  # noqa: E402  (draws the small model and imports pc/convert_27b.py)
import variant_27b as vt  # noqa: E402
import upload_model  # noqa: E402
from gguf_read import Gguf, open_source  # noqa: E402

cv = syn.cv


def gguf_of(path):
    return Gguf(open_source(path), {cv.PTQ1_0: (128, cv.BLK)})


def built_in(g, s, opt, out):
    """The built-in file and its model.idx as the real ones are made, with an MTP head of random bytes."""
    cv.convert(g, s, dict(opt), out, out)                       # (the core and the extension, from the side files)
    o2 = dict(opt, mtp="head.npz")
    recs, gpu_size, _, layers, _, _ = cv.plan(g, s, o2)
    m = o2["_mtp"]
    w = out / cv.WEIGHTS_NAME
    assert w.stat().st_size == m["off"]
    with open(w, "ab") as f:
        f.write(syn.rng.integers(0, 256, m["end"] - m["off"], dtype=np.uint8).tobytes())
    idx = cv.model_idx(s, recs, gpu_size, layers, o2, "/data/" + cv.WEIGHTS_NAME)
    (out / "model.idx").write_bytes(idx)
    return idx, m


def patched(src, dst, g, edits):
    """A copy of the GGUF src with some tensors' bytes changed: edits = [(tensor, byte offset in it, bytes)]."""
    shutil.copyfile(src, dst)
    with open(dst, "r+b") as f:
        for name, off, b in edits:
            t = g.tensors[name]
            assert off + len(b) <= t.nbytes
            f.seek(t.offset + off)
            f.write(b)


def trit_bytes(n, seed):   # n PTQ1_0 trit bytes (qs / qh values), scales untouched
    return np.random.default_rng(seed).integers(0, 256, n, dtype=np.uint8).tobytes()


class ShapeOfIdx:
    """What convert_27b.plan and model_idx read of a GGUF's shape (cv.Shape), from a 27B model.idx instead."""

    def __init__(self, d):
        (self.n_layers, self.hidden, self.inter, self.n_heads, self.n_kv, self.head_dim, _, _, _,
         _) = struct.unpack_from("<10I", d, 4)
        self.eps, self.rope_theta = struct.unpack_from("<2f", d, 44)
        x = struct.unpack_from("<16I", d, 192)
        self.n_kh, self.n_vh, self.dk, self.dv, self.rope_dim = x[:5]
        self.had_block, self.every, self.conv_k = x[9], 4, 4
        n = struct.unpack_from("<I", d, 188)[0]
        recs = [struct.unpack_from("<QQIIQI", d, 256 + 36 * i) for i in range(n)]
        self.vocab = recs[0][2]
        sig = next(r for r in recs if r[5] == cv.F_SIGNS)
        self.sign_widths = [sig[4] >> (16 * i) & 0xFFFF for i in range(sig[2])]
        self.signs = np.ones(sig[3], np.float32)
        ext = vt.read_idx(d)["ext"]
        self.n_layers += len(ext["layers"]) if ext else 0   # (the header counts the core's layers)

    def full(self, i):
        return i % self.every == self.every - 1


def main():
    fails = 0

    def ok(cond, what):
        nonlocal fails
        print(("ok    " if cond else "FAIL  ") + what)
        fails += not cond

    quiet = contextlib.redirect_stdout(io.StringIO())
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        td = Path(td)
        syn.write_gguf(td / "tiny.gguf")
        keep = syn.rng.permutation(syn.VOCAB)[:syn.VOCAB - 12]
        np.save(td / "keep.npy", keep)
        base_ids, chat = keep[:192], keep[192:320]
        code = np.concatenate([chat[:70], keep[320:378]])
        np.savez(td / "slots.npz", base=base_ids, chat_slot=chat, code_slot=code)
        g = gguf_of(td / "tiny.gguf")
        s = cv.Shape(g)
        full = [i for i in range(s.n_layers) if s.full(i)]
        opt = dict(head=448, groups=0, calib=None, safety=1.0, ab8=True, state32=False, state8=True, drop={1},
                   layout="tl4t13s4", keep=str(td / "keep.npy"), slots=str(td / "slots.npz"), kv=(3, 3),
                   window={full[0]}, window_size=64, ext=True)
        with quiet:
            idx, mtp = built_in(g, s, opt, td / "built")
        base_file = td / "built" / cv.WEIGHTS_NAME
        base = base_file.read_bytes()
        ix = vt.read_idx(idx)
        ok(ix["flags"] == 1 | 2 | 4 | 16 | 32 | 64 | 128 and ix["mtp"]["end"] == len(base),
           f"the built-in file: {len(base)} bytes, flags {ix['flags']} (slot, extension, MTP head)")

        # 1. the same GGUF: the same file, without slots.npz
        (td / "slots.npz").unlink()
        with quiet:
            sha, changed = vt.variant(g, s, idx, base_file, td / "same", compare=True)
        out = (td / "same" / cv.WEIGHTS_NAME).read_bytes()
        ok(out == base and changed == 0, "the same GGUF: the built-in file again, byte for byte, without side files")
        ok((td / "same" / "model.idx").read_bytes() == idx, "its model.idx: the built-in one")

        # 2. other trits in two matrices, in lm_head's rows and in the embedding; another norm
        rb = s.hidden // 128 * cv.BLK
        tok = int(base_ids[5])     # (a resident row of lm_head)
        rare = int(keep[-3])       # (one kept on the disk)
        pack_tok = int(code[-1])   # (a row only the code pack has)
        edits = [("blk.1.ffn_down.weight", 0, trit_bytes(24, 1)),          # (in the extension: layer 1 is left out)
                 ("blk.2.attn_qkv.weight", 5 * rb + 28, trit_bytes(24, 2)),
                 ("output.weight", tok * rb, trit_bytes(24, 3)), ("output.weight", rare * rb, trit_bytes(24, 4)),
                 ("output.weight", pack_tok * rb + 56, trit_bytes(24, 5)),
                 ("token_embd.weight", 7 * rb, trit_bytes(24, 6)),
                 ("blk.0.attn_norm.weight", 0, np.float32([1.5, -2.0]).tobytes())]
        patched(td / "tiny.gguf", td / "other.gguf", g, edits)
        g2 = gguf_of(td / "other.gguf")
        s2 = cv.Shape(g2)
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            vt.variant(g2, s2, idx, base_file, td / "other", compare=True)
        got = (td / "other" / cv.WEIGHTS_NAME).read_bytes()
        np.savez(td / "slots.npz", base=base_ids, chat_slot=chat, code_slot=code)
        with quiet:
            cv.convert(g2, s2, dict(opt), td / "direct", td / "direct")
        want = (td / "direct" / cv.WEIGHTS_NAME).read_bytes()
        ok(len(got) == len(base) and got[:len(want)] == want,
           "other trits: the same bytes as a whole conversion with the side files")
        ok(got[mtp["off"]:] == base[mtp["off"]:], "the built-in MTP head after them")
        names = sorted(ln.split(":")[0] for ln in log.getvalue().splitlines() if "differs from the built-in" in ln)
        expect = sorted(["0.attn_norm", "1.wdown", "2.w_in", "embed", "lm_head", "lm_head_all", "pack_code", "rare"])
        ok(names == expect, f"--compare names the records that changed: {', '.join(names)}")

        # 3. other scales in a matrix (blk.3.ffn_up: its row 0's first block)
        t = g.tensors["blk.3.ffn_up.weight"]
        d = np.frombuffer(g.read(t, 26, 2), np.float16)
        patched(td / "tiny.gguf", td / "scales.gguf", g, [("blk.3.ffn_up.weight", 26, (d * 3).tobytes())])
        g3 = gguf_of(td / "scales.gguf")
        with quiet:
            vt.variant(g3, cv.Shape(g3), idx, base_file, td / "scales")
        sc = (td / "scales" / cv.WEIGHTS_NAME).read_bytes()
        r = next(r for r in vt.check(g3, cv.Shape(g3), idx, vt.Base(base_file, len(base)))[2] if r.name == "3.wgu")
        lay = cv.LAYOUTS["tl4t13s4"]()
        trits, scales = lay.weights(sc[r.off:r.off + r.size], r.rows, r.cols)
        want_t, _ = cv.ptq1_trits(np.frombuffer(g3.read(t, 0, t.nbytes), np.uint8).reshape(-1, cv.BLK))
        want_t = want_t.reshape(t.rows, t.cols)
        same_table = sc[r.off + r.size - 64:r.off + r.size] == base[r.off + r.size - 64:r.off + r.size]
        ok(np.array_equal(trits[t.rows:2 * t.rows], want_t) and same_table,
           "other scales: the trits exact, the matrix's table the built-in one")
        new, old = float(d[0]) * 3, float(scales[t.rows, 0])
        ok(abs(old - new) <= 0.3 * abs(new), f"its changed scale in 4 bits: {old:.5f} for {new:.5f}")

        # 4. refused
        (td / "short.bin").write_bytes(base[:-4096])
        try:
            vt.variant(g, s, idx, td / "short.bin", td / "x")
            ok(False, "a built-in file of another length: refused")
        except ValueError as e:
            ok("bytes" in str(e), f"a built-in file of another length: refused ({e})")
        with quiet:
            other_plan = dict(opt, window_size=128)
            recs, gpu_size, _, layers, _, _ = cv.plan(g, s, dict(other_plan, mtp="x"))
            idx2 = cv.model_idx(s, recs, gpu_size, layers, other_plan, "/data/" + cv.WEIGHTS_NAME)
        try:
            vt.check(g, s, idx2)
            ok(False, "a model.idx with another window: refused")
        except ValueError as e:
            ok("differs" in str(e), "a model.idx with another window: refused")

        # 5. the command line, and the upload's check of the folder
        cmd = [sys.executable, str(ROOT / "pc" / "variant_27b.py"), f"--gguf={td / 'other.gguf'}",
               f"--idx={td / 'built' / 'model.idx'}"]
        r1 = subprocess.run(cmd + ["--check"], capture_output=True, text=True)
        ok(r1.returncode == 0 and "fits" in r1.stdout, "--check: the GGUF fits")
        r2 = subprocess.run(cmd + [f"--base={base_file}", f"--out={td / 'cli'}"], capture_output=True, text=True)
        ok(r2.returncode == 0 and (td / "cli" / cv.WEIGHTS_NAME).read_bytes() == got, "--out: the same file")
        upload_model.ASSETS27 = td / "built"
        files = upload_model.check_folder(td / "cli")
        ok([p.name for p, _ in files] == [cv.WEIGHTS_NAME, "model.idx"], "pc/upload_model.py takes the folder")
        with open(td / "cli" / cv.WEIGHTS_NAME, "r+b") as f:
            f.truncate(mtp["off"])
        try:
            upload_model.check_folder(td / "cli")
            ok(False, "pc/upload_model.py: a file without its MTP head refused")
        except SystemExit as e:
            ok("bytes" in str(e), "pc/upload_model.py: a file without its MTP head refused")

    # 6. the real model.idx
    real = (ROOT / "chat" / "assets_27b" / "model.idx").read_bytes()
    try:
        ok(vt.check(None, ShapeOfIdx(real), real) is not None,
           f"chat/assets_27b/model.idx: its plan rebuilt gives it again ({len(real)} bytes, options "
           f"{ {k: v for k, v in vt.options(ShapeOfIdx(real), vt.read_idx(real)).items() if v} })")
    except ValueError as e:
        ok(False, f"chat/assets_27b/model.idx: {e}")
    print("all passed" if not fails else f"{fails} failed")
    return fails


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
