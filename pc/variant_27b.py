"""Another Ternary Bonsai 2.5 27B (a fine-tune, an uncensored or abliterated version: its GGUF in PTQ1_0, with the
built-in model's tensors and shapes) -> a folder for the app's models folder (chat/models.h).

The built-in model's file was made with side files that are not in this repository: the 4-bit scale tables, lm_head's
two token packs and the MTP head made ternary in the cloud. This script needs none of them. It takes the built-in
model's plan from chat/assets_27b/model.idx and those parts from its weights file, and makes everything else from the
other GGUF with pc/convert_27b.py's own code:
  - every ternary matrix and every small tensor from the other GGUF, in the built-in layout, each matrix with the
    built-in file's 4-bit scale table (one per matrix, as the kernels take it);
  - lm_head's rows in the built-in order (its ids record), and its slot's two token packs;
  - the embedding rows and the rows of lm_head kept on the disk, as the GGUF has them;
  - the MTP head: the built-in model's bytes. It only drafts tokens, and the model checks every one, so the answers
    are the other model's own; the further its weights are from the built-in ones, the fewer drafts it accepts.
The result's model.idx is the built-in one, byte for byte: the app takes the folder only then (chat/models.c).

  python pc/variant_27b.py --gguf=PATH|URL --base=PATH|URL --out=DIR [--cache=DIR] [--idx=FILE] [--compare]
      --gguf     the other model's GGUF (a path, or a URL read by ranges; --cache=DIR keeps what is read)
      --base     the built-in weights file, bonsai-2.5-27b-t1.bin (6 051 082 240 bytes; a path or a URL): about
                 90 MiB of it is read (the ids, the scale tables, the MTP head)
      --out      writes DIR/bonsai-2.5-27b-t1.bin and DIR/model.idx; then: python pc/upload_model.py --model DIR
      --idx      the built-in model.idx (default chat/assets_27b/model.idx)
      --compare  also reads the built-in file whole and names the records that differ from it
  python pc/variant_27b.py --gguf=PATH|URL --check [--idx=FILE]
      only whether the GGUF fits the built-in plan (its header is all that is read)
"""

import struct
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import convert_27b as cv  # noqa: E402
from gguf_read import Gguf, open_source  # noqa: E402

IDX_DEFAULT = HERE.parent / "chat" / "assets_27b" / "model.idx"
REC = struct.Struct("<QQIIQI")


def read_idx(d):
    """The parts of a 27B model.idx this needs: flags and the header's 16 values, the core's records, the extension's
    layers and the MTP head's range."""
    if d[:4] != b"PMT5" or len(d) < 256:
        raise ValueError("not a 27B model.idx (PMT5)")
    n = struct.unpack_from("<I", d, 188)[0]
    x = struct.unpack_from("<16I", d, 192)
    recs = [REC.unpack_from(d, 256 + 36 * i) for i in range(n)]
    at, ext, mtp = 256 + 36 * n, None, None
    if x[8] & 64:
        magic, ne, nl, head_rows, *lay4, eoff, esize = struct.unpack_from("<4s3I4IQQ", d, at)
        assert magic == b"PEXT"
        ext = dict(layers=list(lay4[:nl]), off=eoff, end=eoff + esize, head_rows=head_rows)
        at += 48 + 36 * ne
    if x[8] & 128:
        magic, nm, moff, msize = struct.unpack_from("<4sIQQ", d, at)
        assert magic == b"PMTP"
        mtp = dict(off=moff, end=moff + msize)
    return dict(x=x, flags=x[8], recs=recs, ext=ext, mtp=mtp)


def options(s, ix):
    """convert_27b's options of the built-in file, from its model.idx."""
    x, flags, recs = ix["x"], ix["flags"], ix["recs"]
    tern = [r[5] for r in recs if r[5] in cv.TERNARY_FMTS]
    if x[11]:
        raise ValueError("the built-in file has lm_head's probe groups: their margins need measured hidden states")
    full = [i for i in range(s.n_layers) if s.full(i)]
    window = {i for j, i in enumerate(full) if x[15] >> j & 1}
    return dict(layout=cv.LAYOUT_OF_FMT[tern[0]], ab8=any(r[5] == cv.F_I8 for r in recs), head=x[10], groups=0,
                calib=None, safety=1.0, state8=bool(flags & 16), state32=not flags & 24,
                drop=set(ix["ext"]["layers"]) if ix["ext"] else set(), kv=(x[13] & 255, x[13] >> 8 & 255),
                window=window, window_size=x[14] if window else 2048, slots="(built-in)" if flags & 32 else None,
                keep=None, ext=bool(ix["ext"]), mtp="(built-in)" if ix["mtp"] else None, ext_only=False,
                mtp_only=False)


class Base:
    """The built-in weights file (a path, URL, or all-in-one Fake PKG path/URL): the few parts taken from it."""

    def __init__(self, where, size, cache=None):
        w_str = str(where)
        if w_str.split("?", 1)[0].lower().endswith(".pkg"):
            from fpkg_read import FpkgArchive
            self.src = FpkgArchive(w_str, cache=cache).open_inner(f"models/{cv.WEIGHTS_NAME}")
        else:
            self.src = open_source(where, cache)
        if self.src.size != size:
            raise ValueError(f"{where}: {self.src.size} bytes, the built-in model's file has {size}")

    def read(self, off, n):
        if n <= 4096 and hasattr(self.src, "_fetch"):   # (a URL: a scale table alone, not the 1 MiB around it)
            return self.src._fetch(off, off + n - 1)
        return self.src.read(off, n)

    def u32s(self, rec):   # an ids record's values
        return np.frombuffer(self.read(rec[0], rec[1]), np.uint32).astype(np.int64)

    def table(self, r):   # a tl4t13s4 matrix's 16 multipliers: its last 64 bytes
        return np.frombuffer(self.read(r.off + r.size - 64, 64), np.float32).copy()


def lm_rows(ix, base):
    """lm_head's rows as the built-in file has them: (resident ids, the others, the slot's packs or None)."""
    recs, x, flags = ix["recs"], ix["x"], ix["flags"]
    ids_recs = [r for r in recs if r[5] == cv.F_IDS]
    ids = base.u32s(ids_recs[-1])
    if len(np.unique(ids)) != len(ids):
        raise ValueError("the built-in file's ids record repeats a token")
    head = x[10]
    res, rare = ids[:head], ids[head:]
    packs = None
    if flags & 32:   # (r0: the first slot row a swap rereads, in the packs' records; their ids after the base's)
        r0 = next(r[4] for r in recs if r[5] == cv.F_PACK)
        code = base.u32s(ids_recs[-2])
        packs = dict(base=r0, fixed=0, chat=res[r0:], code=code)
    return res, rare, packs


def make_plan(g, s, ix, base):
    """convert_27b.plan for the built-in options, lm_head's order from the built-in file."""
    opt = options(s, ix)
    if base is not None:
        res, rare, packs = lm_rows(ix, base)
    else:   # (--check: any order of the right sizes gives the same model.idx)
        n_ids = next(r for r in reversed(ix["recs"]) if r[5] == cv.F_IDS)[2]
        res, rare = np.arange(ix["x"][10]), np.arange(ix["x"][10], n_ids)
        packs = None
        if ix["flags"] & 32:
            r0 = next(r[4] for r in ix["recs"] if r[5] == cv.F_PACK)
            packs = dict(base=r0, fixed=0, chat=res[r0:], code=np.zeros(len(res) - r0, np.int64))
    saved = cv.slot_order, cv.lm_head_order
    cv.slot_order = lambda s_, o: (res, rare, packs)
    cv.lm_head_order = lambda s_, head, keep: (res, rare)
    try:
        recs, gpu_size, total, layers, res_, rare_ = cv.plan(g, s, opt)
    finally:
        cv.slot_order, cv.lm_head_order = saved
    return opt, recs, gpu_size, total, layers, res, rare


def same_index(built, mine):
    """None if the two indexes are the same but for the weights path (bytes 52 to 180), else where they differ."""
    if len(built) != len(mine):
        return f"{len(mine)} bytes, the built-in one {len(built)}"
    for i, (a, b) in enumerate(zip(built, mine)):
        if a != b and not 52 <= i < 180:
            return f"byte {i}"
    return None


def check(g, s, built, base=None):
    ix = read_idx(built)
    opt, recs, gpu_size, total, layers, res, rare = make_plan(g, s, ix, base)
    mine = cv.model_idx(s, recs, gpu_size, layers, opt, "/data/" + cv.WEIGHTS_NAME)
    where = same_index(built, mine)
    if where:
        raise ValueError(f"this GGUF does not give the built-in model.idx (it differs at {where}): another shape or "
                         "another set of tensors; the app would not load it")
    return ix, opt, recs, res, rare


def variant(g, s, built, base_where, out_dir, compare=False, cache=None):
    ix = read_idx(built)
    whole = (ix["mtp"] or ix["ext"] or {}).get("end") or max(r[0] + r[1] for r in ix["recs"])
    base = Base(base_where, whole, cache)
    ix, opt, recs, res, rare = check(g, s, built, base)
    ext, mtp = opt["_ext"], opt["_mtp"]
    lay = cv.LAYOUTS[opt["layout"]]()
    named = getattr(lay, "named", False)
    packs = opt["_packs"]
    H = s.hidden
    signs_rec = next(r for r in recs if r.fmt == cv.F_SIGNS)
    if not np.array_equal(np.frombuffer(base.read(signs_rec.off, signs_rec.size), np.float32), s.signs):
        print("note: this GGUF's rotation signs are not the built-in model's: the built-in MTP head will accept "
              "few drafts (the answers stay the model's own)")
    rows = cv.Rows(g)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / cv.WEIGHTS_NAME
    t0 = time.time()
    head_bytes = head_table = None
    same = changed = 0
    with open(path, "wb") as fo:
        f = cv.InOrder(fo.write)
        todo = sorted(recs, key=lambda r: r.off) + (ext["recs"] if ext else [])
        for r in todo:
            f.goto(r.off)
            if r.fmt in cv.TERNARY_FMTS:
                srcs = {s_ for s_, _ in r.rowmap if s_ not in ("probe", "zero")}
                for src in srcs:
                    rows.load(src)
                mr = cv.matrix_rows(rows, r.rowmap, H if r.cols == H else r.cols, None)
                table = base.table(r) if named else None
                data = lay.pack(mr, r.cols, table) if named else lay.pack(mr, r.cols)
                if r.name == "lm_head":
                    head_bytes, head_table = data, table
                for src in srcs:
                    if src != "output.weight":
                        rows.drop(src)
            elif r.fmt == cv.F_T1ROW:
                t = g.tensors["token_embd.weight"]
                data = b"".join(g.read(t, o, min(64 << 20, t.nbytes - o)) for o in range(0, t.nbytes, 64 << 20))
            elif r.fmt == cv.F_RARE:
                data = rows.get("output.weight", list(map(int, rare)))
            elif r.fmt == cv.F_GROUPS:
                data = struct.pack("<I", len(rare))
            elif r.name == "probe_margin":
                data = bytes(4)
            elif r.fmt == cv.F_PACK:
                full = head_bytes
                if r.name == "pack_code":   # (the slot's rows from r0 on with the code pack's ids)
                    code_map = [("output.weight", int(t)) for t in np.concatenate([res[:r.scales], packs["code"]])]
                    full = lay.pack(cv.matrix_rows(rows, code_map, H, None), H, head_table)
                data = b"".join(full[a:a + n].tobytes() for a, n in cv.pack_ranges(lay.size, len(res), r.scales, H))
            elif r.fmt == cv.F_IDS:
                data = base.read(r.off, r.size)   # (ids and the code pack's ids: the built-in order)
            elif r.fmt == cv.F_SIGNS:
                data = s.signs.astype(np.float32).tobytes()
            else:
                data = cv.make_small(g, s, r)
            data = bytes(np.asarray(data, np.uint8).tobytes() if isinstance(data, np.ndarray) else data)
            if len(data) != r.size:
                raise ValueError(f"{r.name}: {len(data)} bytes made, {r.size} planned")
            if compare and base.read(r.off, r.size) == data:
                same += 1
            elif compare:
                changed += 1
                print(f"{r.name}: differs from the built-in model", flush=True)
            f.write(data)
        f.goto(ext["end"] if ext else max(r.off + r.size for r in recs))
        if mtp:   # the built-in MTP head, as it is
            f.goto(mtp["off"])
            for o in range(mtp["off"], mtp["end"], 16 << 20):
                f.write(base.read(o, min(16 << 20, mtp["end"] - o)))
        if f.pos != whole:
            raise ValueError(f"{f.pos} bytes written, the built-in file has {whole}")
    (out_dir / "model.idx").write_bytes(built)
    print(f"{path}: {whole} bytes, sha256 {f.h.hexdigest()} ({time.time() - t0:.0f} s)")
    if compare:
        print(f"{changed} of {changed + same} records differ from the built-in model" +
              ("" if changed else ": this GGUF is the built-in model"))
    return f.h.hexdigest(), changed


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    arg = lambda k, d=None: next((a.split("=", 1)[1] for a in sys.argv if a.startswith(f"--{k}=")), d)
    if not arg("gguf"):
        sys.exit(__doc__)
    built = Path(arg("idx", str(IDX_DEFAULT))).read_bytes()
    g = Gguf(open_source(arg("gguf"), arg("cache")), {cv.PTQ1_0: (128, cv.BLK), cv.PQ2_0: (128, 34)})
    s = cv.Shape(g)
    try:
        if "--check" in sys.argv:
            check(g, s, built)
            print("this GGUF fits the built-in model's plan")
            return
        if not arg("base") or not arg("out"):
            sys.exit("--base=the built-in bonsai-2.5-27b-t1.bin and --out=DIR are needed (or --check)")
        variant(g, s, built, arg("base"), Path(arg("out")), "--compare" in sys.argv)
    except ValueError as e:
        sys.exit(f"cannot make it: {e}")


if __name__ == "__main__":
    main()
