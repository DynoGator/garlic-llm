"""Ternary Bonsai 2.5 27B (its GGUF in PTQ1_0) -> the 27B mode's weights file and model.idx (chat/engine_t27.inc).

The weights stay exactly what the GGUF has: the ternary blocks are moved, never decoded and encoded again. What changes
is only where they are:
  - the matrices in the layout of the GPU kernels (LAYOUT below, "t1" by default), with the engine's row order: q | k
    | v | gate of the full-attention layers (the GGUF interleaves q and gate per head), q | k | v | z of the Gated
    DeltaNet layers with the value heads back in the order the engine uses (grouped by key head; the GGUF has them
    tiled, see GDN_V below), gate | up;
  - alpha and beta of the Gated DeltaNet layers (f32 in the GGUF, on the input before the rotation) in fp16 (or int8
    with --ab8), as one small matrix after the layer's other tensors;
  - lm_head: the --head most frequent rows (pc/vocab_order_27b.npy) in GPU memory, then one probe row per group of the
    others, which stay on the disk grouped (engine_t27.inc t27_rare); the margins of the groups come from measured
    hidden states (--calib); without them there are no probes and the rows on the disk are never drawn;
  - the embedding rows on the disk as the GGUF has them (the CPU reads one per token and rotates it back).

File: [GPU part: final_norm, layers, lm_head, signs, probe margins][embedding rows][rare rows][groups][ids]
      [extension, --ext: the --drop layers and lm_head whole, for an engine with a second block of GPU memory].

  python convert_27b.py --gguf=PATH|URL --out=DIR             the whole conversion (in the cloud: 6 GB in, 5.5 out)
          [--head=65536] [--groups=1024 --calib=hidden.npy] [--ab8] [--state32 | --state8] [--drop=14,13] [--cache=DIR]
          [--layout=t1|tl4t7|tl4t13|tl4t13s8|tl4t13s4 [--s4-tables=DIR|FILE.npz]] [--kv=4,4|3,3|2,3]
          [--slots=vocab_slots.npz]   lm_head = a fixed base + a slot that holds the chat pack or the code pack (the
          engine swaps them from the disk: engine_lm_pack); the npz has base, chat_slot and code_slot (token ids)
          [--window=39,55,3,35,19,15,7,43 [--window-size=2048]]   those full-attention layers attend to the last
          positions only (model.idx keeps them; the engine gives them a cache of window + 64 positions, a ring)
          [--ext]   after the file as it is, an extension: the layers --drop leaves out and lm_head with every row of
          the keep list (in the ids record's order), with their records after model.idx's (flag 64, "PEXT"). An engine
          with a second block of GPU memory loads the whole model from it; one without, the file as before (the
          extension is past what it reads). The file before the extension is the same bytes as without --ext.
          [--mtp=mtp_head.npz]   (with --ext) after the extension, the model's MTP head (blk.64 of the -mtp GGUF)
          made ternary in the cloud (its export: trits in the rotated basis, 4-bit scale codes, row maxima and
          tables per matrix, signs_10240, the norms): 13 records (chat/engine_spec27.inc), model.idx flag 128 and a
          "PMTP" table after the extension's. --mtp-only: that section alone (NAME.mtp, or appended on the console to
          the file with its extension)
  python convert_27b.py --gguf=URL --ext-only [--out=DIR | --to-ps4=/data/NAME.bin] ...   the extension alone (and
          model.idx), with the options of the file it extends: written as NAME.ext to DIR, or appended on the console
          to that file (made in memory, sent in one go; the file must have the size of the one it extends; then read back
          whole through sha256s unless --no-reread: the extension's, and with --core-sha=HEX the file's before it)
  python convert_27b.py --gguf=URL --to-ps4=/data/bonsai-2.5-27b-t1.bin [--idx-out=DIR] ...   the same, streamed to
          the console over FTP as it is made (PS4_IP, see build.py): nothing on the PC's disk but model.idx. It goes
          up as NAME.part; then LIST gives its size, it is read back through a sha256 (--no-reread skips that) and
          renamed to NAME. Without --cache the GGUF is read by ranges into memory only.
          [--via-file=DIR]: written to DIR first, sent, checked the same way and deleted from DIR.
  python convert_27b.py --gguf=URL --idx-only --idx-out=DIR   model.idx alone, from the header (nothing else read)
  python convert_27b.py --gguf=URL --verify --cache=DIR       byte-for-byte check on a few tiles of every kind of
                                                              tensor, fetched with HTTP range requests
"""

import hashlib
import struct
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gguf_read import Gguf, open_source  # noqa: E402

PTQ1_0, PQ2_0 = 143, 142
BLK = 28                     # bytes of a PTQ1_0 block of 128 weights: qs[24], qh[2], d (fp16)
TILE = 64                    # rows per tile of the t1 layout
PACK_ROWS = 8192             # tl4 codes made this many rows at a time (tile-major: the pieces join into the same bytes;
                             # lm_head's 107 712 rows at once took more than 4 GiB of temporaries)
ALIGN = 256
WEIGHTS_NAME = "bonsai-2.5-27b-t1.bin"
MAX_SEQ = 8192               # model.idx max_seq: one TurboQuant block (the engine lays out 16K / 32K from it)
IM_START, EOS, EOS2 = 248045, 248046, 248044

# formats of model.idx records (chat/engine.h, engine_t27.inc)
F_F32, F_IDS, F_T1, F_T1ROW, F_RARE, F_GROUPS, F_F16, F_I8, F_SIGNS = 0, 7, 9, 10, 11, 12, 13, 14, 15
# kernels-27b's tl4 layout: t7, t13, cb6, t13 + 8-bit scales, t13 + 4-bit scales with a table
F_TL4, F_TL4_T13, F_TL4_CB6, F_TL4_T13S8, F_TL4_T13S4 = 16, 17, 18, 19, 20
F_PACK = 21   # a pack of lm_head's slot (--slots): its rows' codes, 4-bit scales and floats, as lm_head has them
TERNARY_FMTS = (F_T1, F_TL4, F_TL4_T13, F_TL4_CB6, F_TL4_T13S8, F_TL4_T13S4)


# ---- PTQ1_0 blocks ------------------------------------------------------------------------------------------------
# A block of 128 weights: qs[0..15] hold weights m + 16 n (byte m, trit n), qs[16..23] weights 80 + m + 8 n, qh[0..1]
# weights 120 + h + 2 n (4 trits each); trit n = 0 the most significant; d is fp16. A byte holds the base-3 number T of
# its trits (0..242; qh: 3 x the 4-trit number) as ceil(T * 256 / 243).

def ptq1_trits(blocks):
    """(n, 28) uint8 -> (n, 128) int8 trits in {-1, 0, 1} and (n,) uint16 scale bits. Decodes T = q * 243 // 256 and
    its base-3 digits (not the kernels' multiply-and-shift, so the two check each other)."""
    b = np.asarray(blocks, dtype=np.uint8).reshape(-1, BLK)
    out = np.empty((b.shape[0], 128), np.int8)
    T = (b[:, :24].astype(np.int32) * 243) >> 8            # (n, 24)
    for n in range(5):
        digit = (T // 3 ** (4 - n)) % 3 - 1
        out[:, np.arange(16) + 16 * n] = digit[:, :16]
        out[:, 80 + np.arange(8) + 8 * n] = digit[:, 16:24]
    Th = ((b[:, 24:26].astype(np.int32) * 243) >> 8) // 3   # (n, 2): the 4-trit numbers
    for n in range(4):
        out[:, 120 + np.arange(2) + 2 * n] = (Th // 3 ** (3 - n)) % 3 - 1
    d = b[:, 26].astype(np.uint16) | b[:, 27].astype(np.uint16) << 8
    return out, d


def ptq1_encode(trits, dbits):
    """The inverse of ptq1_trits (for probe rows and PQ2_0 sources): (n, 128) trits, (n,) fp16 bits -> (n, 28)."""
    t = np.asarray(trits, np.int32).reshape(-1, 128) + 1
    n = t.shape[0]
    out = np.zeros((n, BLK), np.uint8)
    T = np.zeros((n, 24), np.int32)
    for k in range(5):
        T[:, :16] = T[:, :16] * 3 + t[:, np.arange(16) + 16 * k]
        T[:, 16:] = T[:, 16:] * 3 + t[:, 80 + np.arange(8) + 8 * k]
    out[:, :24] = (T * 256 + 242) // 243
    Th = np.zeros((n, 2), np.int32)
    for k in range(4):
        Th = Th * 3 + t[:, 120 + np.arange(2) + 2 * k]
    out[:, 24:26] = (Th * 3 * 256 + 242) // 243
    db = np.asarray(dbits, np.uint16)
    out[:, 26], out[:, 27] = db & 255, db >> 8
    return out


def kernel_trit(q, n):
    """How the GPU kernels and the engine read trit n of byte q: ((q * 3^n) & 255) * 3 >> 8."""
    return (((q * 3 ** n) & 255) * 3 >> 8) - 1


def pq2_to_ptq1(blocks):
    """PQ2_0 (2 bits per weight, 00 = -1, 01 = 0, 10 = +1; fp16 scale per 128; 34 bytes) -> PTQ1_0 blocks, exact for
    ternary weights (a code 11 = +2 cannot be ternary: refused)."""
    b = np.asarray(blocks, np.uint8).reshape(-1, 34)
    q = np.stack([(b[:, 2:] >> s) & 3 for s in (0, 2, 4, 6)], axis=2).reshape(-1, 128).astype(np.int8)
    if (q == 3).any():
        raise ValueError("PQ2_0 block with a +2 weight: not ternary")
    d = b[:, 0].astype(np.uint16) | b[:, 1].astype(np.uint16) << 8
    return ptq1_encode(q - 1, d)


# ---- the t1 layout (shaders/q27.cl t1_mm_ref) ----------------------------------------------------------------------
# A matrix of rows x cols (rows a multiple of 64): dword k of block b of row r of tile T at ((T * nb + b) * 7 + k) * 64
# + (r % 64), nb = cols / 128. The same bytes as the GGUF rows, only moved.

def t1_tiles(rows_bytes, cols):
    """(64 x n_tiles rows, cols / 128 * 28) uint8 -> the t1 bytes of those tiles."""
    nb = cols // 128
    a = np.ascontiguousarray(rows_bytes, np.uint8).reshape(-1, TILE, nb * 7, 4)   # tile, row, dword, byte
    return np.ascontiguousarray(a.transpose(0, 2, 1, 3)).reshape(-1)             # tile, dword, row, byte


def t1_rows(tile_bytes, cols):
    """The inverse of t1_tiles: t1 bytes -> rows of GGUF blocks."""
    nb = cols // 128
    a = np.frombuffer(bytes(tile_bytes), np.uint8).reshape(-1, nb * 7, TILE, 4)
    return np.ascontiguousarray(a.transpose(0, 2, 1, 3)).reshape(-1, nb * BLK)


def t1_weights(data, rows, cols):
    """The t1 layout's weights: (trits [rows][cols], scales float32 [rows][cols / 128])."""
    t, d = ptq1_trits(t1_rows(data, cols)[:rows].reshape(-1, BLK))
    return t.reshape(rows, cols), d.view(np.float16).astype(np.float32).reshape(rows, cols // 128)


class Layout:
    """How a ternary matrix sits in the GPU part (model.idx fmt): size(rows, cols) -> (bytes, offset of the scales),
    pack(PTQ1_0 rows, cols) -> bytes, weights(bytes, rows, cols) -> (trits, scales float32 [rows][cols / 128]) to check
    it, and back(bytes, cols) -> the GGUF's rows again for the layouts that only move bytes (None for the others).
    lossy: the scales are rounded (8 bits); the trits are always exact."""

    def __init__(self, name, fmt, size, pack, weights, back=None, lossy=False):
        self.name, self.fmt, self.size, self.pack, self.weights, self.back = name, fmt, size, pack, weights, back
        self.lossy = lossy


def tern_module():
    """kernels-27b's pc/tern.py (the tl4 layout's packer): here, or in the folder GARLIC_TERN / --tern names."""
    import os
    extra = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--tern=")), os.environ.get("GARLIC_TERN"))
    if extra and extra not in sys.path:
        sys.path.insert(0, extra)
    import tern
    return tern


def scale_table(s, levels=16, iters=40, samples=2_000_000, seed=0):
    """The 16 multipliers of a matrix's 4-bit scales, as the cloud measured them (KL 0.0010): z = log2(scale / its
    row's largest) over the matrix's non-zero scales (a matrix made of several GGUF tensors: all its rows together,
    each with its own largest), at most 2 M of them drawn at random; a 1-D k-means of z started at the quantiles
    (i + 1) / 17, 40 Lloyd iterations; the levels rounded to fp16, ascending; multiplier = 2^level (the top one just
    under 1). The code of a scale is the nearest level in log2."""
    s = np.abs(np.asarray(s, np.float64))
    smax = s.max(axis=1, keepdims=True)
    ok = (s > 0) & (smax > 0)
    z = np.log2(s[ok] / np.broadcast_to(smax, s.shape)[ok])
    if not len(z):
        return np.ones(levels, np.float32)
    if len(z) > samples:
        z = np.random.default_rng(seed).choice(z, samples, replace=False)
    c = np.quantile(z, (np.arange(levels) + 1) / (levels + 1))
    for _ in range(iters):
        cut = (c[1:] + c[:-1]) / 2                      # (nearest level: cut at the midpoints)
        lab = np.searchsorted(cut, z)
        for k in range(levels):
            if (lab == k).any():
                c[k] = z[lab == k].mean()
        c = np.sort(c)
    lv = np.sort(c.astype(np.float16).astype(np.float64))
    return np.exp2(lv).astype(np.float32)


# The cloud's 4-bit scale tables, by the GGUF's tensor names (--s4-tables): a matrix of the engine made from one GGUF
# tensor (o, out, down, lm_head) takes its table; one made from several (gate | up, q | k | v | gate, q | k | v | z)
# gets a k-means of its own over all its scales, since the kernel takes one table per matrix.
S4_TABLES = {}


def load_s4_tables(where):
    """A folder with the cloud's scale4_lv.npy ([n][16] log2 levels) and scale4_names.json (the GGUF names in the
    same order), or an .npz of name -> 16 multipliers."""
    import json
    w = Path(where)
    if w.is_dir():
        lv = np.load(w / "scale4_lv.npy").astype(np.float64)
        names = json.loads((w / "scale4_names.json").read_text(encoding="utf-8"))
        S4_TABLES.update({n: np.exp2(l).astype(np.float32) for n, l in zip(names, lv)})   # (tern.table_from_log2)
    else:
        S4_TABLES.update({k: np.asarray(v, np.float32) for k, v in np.load(w).items()})


def s4_table_of(rowmap):
    """The cloud's table for a matrix made from a single GGUF tensor, else None."""
    srcs = {src for src, _ in rowmap if src not in ("probe", "zero")}
    return S4_TABLES.get(next(iter(srcs))) if len(srcs) == 1 else None


def tl4(cbw, s8=False, s4=False):
    """kernels-27b's tl4 layout (shaders/tern.h): exact ternary codes of 4 weights, t7 (7 bits each) or t13 (two in 13
    bits: PTQ1_0's density; columns a multiple of 256), in planes per (tile, block); then the scales per (tile, block,
    row of the tile): fp16, or (s8) one byte each and one float per row after them (srow: the row's largest / 255), or
    (s4) a nibble each (two blocks a byte) and, after them, each row's largest and the tensor's 16 multipliers."""
    tern = tern_module()
    name, fmt = {(7, False, False): ("tl4t7", F_TL4), (13, False, False): ("tl4t13", F_TL4_T13),
                 (13, True, False): ("tl4t13s8", F_TL4_T13S8), (13, False, True): ("tl4t13s4", F_TL4_T13S4)}[
        (cbw, s8, s4)]

    def codes_bytes(nt, nb):
        return nt * nb * TILE * tern.tl4_dwords(7) * 4 if cbw == 7 else nt * (nb // 2) * 832 * 4

    def size(rows, cols):
        nt, nb = (rows + TILE - 1) // TILE, cols // 128
        assert cbw != 13 or cols % 256 == 0, "t13: columns a multiple of 256"
        c = codes_bytes(nt, nb)
        if s4:
            return c + nt * (nb // 2) * TILE + (nt * TILE + 16) * 4, c
        return c + (nt * nb * TILE + nt * TILE * 4 if s8 else nt * nb * TILE * 2), c

    def pack(rows_bytes, cols, table=None):
        t, d = ptq1_trits(np.asarray(rows_bytes, np.uint8).reshape(-1, BLK))
        R = len(rows_bytes)
        t = t.reshape(R, cols)
        codes = np.concatenate([tern.pack_tl4(tern.codes_t7(t[a:a + PACK_ROWS]), 81, cbw).reshape(-1)
                                for a in range(0, R, PACK_ROWS)])
        s = d.reshape(R, cols // 128).view(np.float16)
        if s8 or s4:
            if (s.astype(np.float32) < 0).any():
                raise ValueError("a negative scale: 8- and 4-bit scales are fractions of the row's largest")
        if s4:
            table = scale_table(s.astype(np.float32)) if table is None else np.asarray(table, np.float32)
            b, srow = tern.pack_scales_u4(s.astype(np.float32), table)
            sc = np.concatenate([b.reshape(-1), srow.astype(np.float32).view(np.uint8)])
        elif s8:
            b, srow = tern.pack_scales_u8(s.astype(np.float32))
            sc = np.concatenate([b.reshape(-1), srow.astype(np.float32).view(np.uint8)])
        else:
            sc = tern.pack_scales_tl4(s).reshape(-1).view(np.uint8)
        return np.concatenate([codes.reshape(-1).view(np.uint8), sc])

    def weights(data, rows, cols):
        nt, nb = (rows + TILE - 1) // TILE, cols // 128
        _, off = size(rows, cols)
        b = np.frombuffer(bytes(data), np.uint8)
        packed = b[:off].view(np.uint32).reshape(nt, nb if cbw == 7 else nb // 2, -1)
        codes = tern.unpack_tl4(packed, rows, cols // 4, 81, cbw)
        t = tern.patterns_t7()[codes.astype(np.int64)].reshape(rows, cols)
        if s4:
            u4 = b[off:off + nt * (nb // 2) * TILE].reshape(nt, nb // 2, TILE)
            srow = b[off + nt * (nb // 2) * TILE:].view(np.float32)
            return t.astype(np.int8), tern.scales_from_u4(u4, srow, rows).astype(np.float32)
        if s8:
            u8 = b[off:off + nt * nb * TILE].reshape(nt, nb, TILE)
            srow = b[off + nt * nb * TILE:off + nt * nb * TILE + nt * TILE * 4].view(np.float32)
            return t.astype(np.int8), tern.scales_from_u8(u8, srow, rows).astype(np.float32)
        d = b[off:].view(np.float16).reshape(nt, nb, TILE).transpose(0, 2, 1).reshape(nt * TILE, nb)[:rows]
        return t.astype(np.int8), d.astype(np.float32)

    def pack_coded(t, code, rowmax, table):
        """As pack, from the trits [R][cols] and the 4-bit scales as they are: codes [R][cols / 128] into `table`
        (16 multipliers, the last 1) and each row's largest scale. Nothing is rounded again."""
        R, nb = code.shape
        assert s4 and R % TILE == 0 and t.shape == (R, nb * 128) and nb % 2 == 0
        codes = np.concatenate([tern.pack_tl4(tern.codes_t7(np.asarray(t[a:a + PACK_ROWS], np.int8)), 81, cbw).reshape(-1)
                                for a in range(0, R, PACK_ROWS)])
        pair = (code[:, 0::2] | (code[:, 1::2] << 4)).astype(np.uint8)
        b = np.ascontiguousarray(pair.reshape(R // TILE, TILE, nb // 2).transpose(0, 2, 1))
        srow = np.concatenate([np.asarray(rowmax, np.float32), np.asarray(table, np.float32)])
        return np.concatenate([codes.reshape(-1).view(np.uint8), b.reshape(-1), srow.view(np.uint8)])

    lay = Layout(name, fmt, size, pack, weights, lossy=s8 or s4)
    lay.named = s4   # (pack takes the matrix's 4-bit scale table: s4_table_of)
    lay.pack_coded = pack_coded
    return lay


def tl4_t7():
    return tl4(7)


LAYOUT_T1 = Layout("t1", F_T1, lambda r, c: ((r + TILE - 1) // TILE * TILE * c // 128 * BLK, 0), t1_tiles, t1_weights,
                   t1_rows)
LAYOUTS = {"t1": lambda: LAYOUT_T1, "tl4t7": tl4_t7, "tl4t13": lambda: tl4(13), "tl4t13s8": lambda: tl4(13, True),
           "tl4t13s4": lambda: tl4(13, s4=True)}
LAYOUT_OF_FMT = {F_T1: "t1", F_TL4: "tl4t7", F_TL4_T13: "tl4t13", F_TL4_T13S8: "tl4t13s8", F_TL4_T13S4: "tl4t13s4"}


# ---- the model's shape and the plan of the file ---------------------------------------------------------------------

class Shape:
    def __init__(self, g):
        m, a = g.meta, g.meta["general.architecture"]
        self.n_layers = m[f"{a}.block_count"]
        self.hidden = m[f"{a}.embedding_length"]
        self.inter = m[f"{a}.feed_forward_length"]
        self.n_heads = m[f"{a}.attention.head_count"]
        self.n_kv = m[f"{a}.attention.head_count_kv"]
        self.head_dim = m[f"{a}.attention.key_length"]
        self.rope_dim = m[f"{a}.rope.dimension_count"]
        self.rope_theta = m[f"{a}.rope.freq_base"]
        self.eps = m[f"{a}.attention.layer_norm_rms_epsilon"]
        self.n_kh = m[f"{a}.ssm.group_count"]
        self.n_vh = m[f"{a}.ssm.time_step_rank"]
        self.dk = m[f"{a}.ssm.state_size"]
        self.dv = m[f"{a}.ssm.inner_size"] // self.n_vh
        self.conv_k = m[f"{a}.ssm.conv_kernel"]
        self.every = m[f"{a}.full_attention_interval"]
        self.vocab = g.tensors["output.weight"].rows
        self.had_block = m["prism.hadamard.block_size"]
        self.sign_widths = list(m["prism.hadamard.sign_widths"])
        self.signs = np.array(m["prism.hadamard.sign_values"], np.float32)
        if m["prism.hadamard.transform"] != "normalized-sylvester-walsh-hadamard" or \
                m["prism.hadamard.axis"] != "input-last-dimension" or m["prism.hadamard.sign_mode"] != "explicit":
            raise ValueError("a rotation this engine does not do")
        if not m.get("prism.hadamard.gdn_v_grouped", False):
            raise ValueError("ssm_out's value heads are tiled: GDN_V would have to permute its columns too")
        if list(m["prism.hadamard.inverse_weight_names"]) != ["token_embd.weight"]:
            raise ValueError("unexpected inverse-rotated tensors")
        if sum(self.sign_widths) != len(self.signs):
            raise ValueError("sign vectors do not add up")

    def full(self, i):
        return i % self.every == self.every - 1


def gdn_v(s, grouped_row, head_dim):
    """The GGUF's row of the engine's (grouped) value-head row: the engine's head j belongs to key head j // rep; the
    GGUF's head t to key head t % n_kh (tiled)."""
    rep = s.n_vh // s.n_kh
    j, d = divmod(grouped_row, head_dim)
    k, v = divmod(j, rep)
    return (v * s.n_kh + k) * head_dim + d


def row_maps(s, layer):
    """{engine tensor: [(gguf tensor, gguf row), ...]} for the ternary matrices of a layer."""
    P = f"blk.{layer}."
    hd, H = s.head_dim, s.hidden
    if s.full(layer):
        q = [(P + "attn_q.weight", h * 2 * hd + j) for h in range(s.n_heads) for j in range(hd)]
        gate = [(P + "attn_q.weight", h * 2 * hd + hd + j) for h in range(s.n_heads) for j in range(hd)]
        k = [(P + "attn_k.weight", r) for r in range(s.n_kv * hd)]
        v = [(P + "attn_v.weight", r) for r in range(s.n_kv * hd)]
        mix = {"wqkv": q + k + v + gate, "wo": [(P + "attn_output.weight", r) for r in range(H)]}
    else:
        kd, vd = s.n_kh * s.dk, s.n_vh * s.dv
        qk = [(P + "attn_qkv.weight", r) for r in range(2 * kd)]
        v = [(P + "attn_qkv.weight", 2 * kd + gdn_v(s, r, s.dv)) for r in range(vd)]
        z = [(P + "attn_gate.weight", gdn_v(s, r, s.dv)) for r in range(vd)]
        mix = {"w_in": qk + v + z, "wout": [(P + "ssm_out.weight", r) for r in range(H)]}
    mix["wgu"] = [(P + "ffn_gate.weight", r) for r in range(s.inter)] + [(P + "ffn_up.weight", r) for r in range(s.inter)]
    mix["wdown"] = [(P + "ffn_down.weight", r) for r in range(H)]
    return mix


class Rec:
    """A record of model.idx: where a tensor goes and how it is made."""

    def __init__(self, name, fmt, rows, cols, size, scales=0, rowmap=None, make=None, gpu=True):
        self.name, self.fmt, self.rows, self.cols, self.size = name, fmt, rows, cols, size
        self.scales, self.rowmap, self.make, self.gpu, self.off = scales, rowmap, make, gpu, 0


# pc/vocab_order_27b.npy: the token ids lm_head keeps, most frequent first, for the 27B's audience. Counts of 17 M
# tokens (Wikipedia and chat in 16 languages, code, grade-school maths) x 0.8, the MTP study's ranks (es/en/pt/ru and
# code, as Zipf frequencies) x 0.2, and 10 % of the tokens of lm_head's calibration set. On held-out text the most
# likely token is outside the first 64K at 2.6 % of positions (the 9B's vocab_order.npy: 8.5 %).
def lm_head_order(s, head, keep_path):
    """Token ids of lm_head's rows in the engine's order: the head most frequent, then the others of the keep list.
    The ids the list leaves out (the 250 padding, audio and vision tokens past the app's tokenizer, as the 9B's
    lm_head) are not in lm_head: they can be read but never drawn."""
    order = np.load(keep_path).astype(np.int64)
    assert len(np.unique(order)) == len(order) and order.max() < s.vocab and head <= len(order)
    return order[:head], order[head:]


def slot_order(s, opt):
    """lm_head with a slot (--slots): its rows are the base, then the slot with the chat pack; the code pack can take
    the slot's place. The ids both packs have go first in the slot, in the same rows, so that a swap rereads only the
    rows from the last whole tile of them on (fixed: that many slot rows stay). Gives (lm_head's ids, the others in
    the keep list's order, {base, fixed, chat, code: the slot's ids in each pack})."""
    z = np.load(opt["slots"])
    base, chat, code = (np.asarray(z[k], np.int64) for k in ("base", "chat_slot", "code_slot"))
    assert len(chat) == len(code) and len(base) % TILE == 0 and len(chat) % TILE == 0, "slot sizes: multiples of 64"
    cs = set(code.tolist())
    shared = [t for t in chat.tolist() if t in cs]
    ss = set(shared)
    slot_chat = np.array(shared + [t for t in chat.tolist() if t not in ss], np.int64)
    slot_code = np.array(shared + [t for t in code.tolist() if t not in ss], np.int64)
    res = np.concatenate([base, slot_chat])
    keep = np.load(opt["keep"]).astype(np.int64)
    kept = set(keep.tolist())
    assert len(set(res.tolist())) == len(res) and set(res.tolist()) <= kept and set(slot_code.tolist()) <= kept
    assert not set(base.tolist()) & set(slot_code.tolist()), "the code pack repeats ids of the base"
    inres = set(res.tolist())
    rare = np.array([t for t in keep.tolist() if t not in inres], np.int64)
    return res, rare, dict(base=len(base), fixed=len(shared) // TILE * TILE, chat=slot_chat, code=slot_code)


def pack_ranges(lay_size, rows, r0, H):
    """Where the rows r0.. of a tl4t13s4 matrix of `rows` rows lie in its bytes: (codes, 4-bit scales, row floats) as
    (start, length) each; the engine's engine_lm_pack reads a pack into the same places."""
    nt_all, t0, nt = rows // TILE, r0 // TILE, (rows - r0) // TILE
    pc = lay_size(TILE, H)[1]                # codes of one tile
    pn = H // 256 * TILE                     # 4-bit scales of one tile
    sc0 = lay_size(rows, H)[1]               # where the scales start
    return [(t0 * pc, nt * pc), (sc0 + t0 * pn, nt * pn), (sc0 + nt_all * pn + r0 * 4, (rows - r0) * 4)]


# The MTP head's records, in the order of chat/engine_spec27.inc (M27_*). fc([norm_e(x), norm_h(h)]) is two matrices,
# one per half of eh_proj's columns: the head was made ternary in a basis turned with signs of its own for those
# 10240 columns (signs_10240), and the engine turns a 5120-wide input with the model's signs for 5120, so each half's
# norm takes the two signs' product (pre_e, pre_h): H(s5 * (x * w * s10 * s5)) = H(s10 * (x * w)).
MTP_NAMES = ("pre_e", "pre_h", "fc_e", "fc_h", "attn_norm", "mlp_norm", "q_norm", "k_norm", "wqkv", "wo", "wgu", "wdown",
             "norm")
MTP_NORMS = {"attn_norm": "attn_norm", "mlp_norm": "post_attention_norm", "q_norm": "attn_q_norm", "k_norm": "attn_k_norm",
             "norm": "shared_head_norm"}


def mtp_plan(s, lay, off0):
    """The head's records from byte off0 of the file on; gives them and where its section ends."""
    H, hd = s.hidden, s.head_dim
    shapes = {"fc_e": (H, H), "fc_h": (H, H), "wqkv": ((2 * s.n_heads + 2 * s.n_kv) * hd, H), "wo": (H, s.n_heads * hd),
              "wgu": (2 * s.inter, H), "wdown": (H, s.inter)}
    recs, off = [], off0
    for name in MTP_NAMES:
        if name in shapes:
            rows, cols = shapes[name]
            size, sc = lay.size(rows, cols)
            r = Rec("mtp." + name, lay.fmt, rows, cols, size, scales=sc, make=("mtp", name))
        else:
            n = hd if name in ("q_norm", "k_norm") else H
            r = Rec("mtp." + name, F_F32, n, 1, n * 4, make=("mtp", name))
        off = (off + ALIGN - 1) // ALIGN * ALIGN
        r.off = off
        off += r.size
        recs.append(r)
    return recs, (off + 4095) // 4096 * 4096


def mtp_make(rec, z, s, lay):
    """One record's bytes from the cloud's export z (an .npz: per GGUF matrix M of blk.64, M.trits int8 [rows][cols] in
    the rotated basis and GGUF row order, M.code [rows][cols / 128], M.rowmax [rows], M.table [16]; signs_10240; the
    norms as multipliers). The matrices the engine joins share a table in the export."""
    name, H = rec.make[1], s.hidden
    if rec.fmt == F_F32:
        if name in ("pre_e", "pre_h"):
            s5, s10 = np.asarray(s.signs[:H], np.float32), np.asarray(z["signs_10240"], np.float32)
            w = z["enorm"] * s10[:H] * s5 if name == "pre_e" else z["hnorm"] * s10[H:] * s5
        else:
            w = z[MTP_NORMS[name]]
        assert len(w) == rec.rows
        return np.asarray(w, np.float32).tobytes()
    P = "blk.64."
    if name in ("fc_e", "fc_h"):
        M, c0 = P + "nextn.eh_proj.weight", 0 if name == "fc_e" else H
        t, code = z[M + ".trits"][:, c0:c0 + H], z[M + ".code"][:, c0 // 128:(c0 + H) // 128]
        return lay.pack_coded(t, code, z[M + ".rowmax"], z[M + ".table"]).tobytes()
    full = next(i for i in range(s.n_layers) if s.full(i))   # (a full-attention layer's row order, with blk.64's names)
    rowmap = [(src.replace(f"blk.{full}.", P), row) for src, row in row_maps(s, full)[name]]
    srcs = list(dict.fromkeys(src for src, _ in rowmap))
    assert all(np.array_equal(z[srcs[0] + ".table"], z[m + ".table"]) for m in srcs), f"{name}: one table for its parts"
    t = np.empty((rec.rows, rec.cols), np.int8)
    code = np.empty((rec.rows, rec.cols // 128), np.uint8)
    rowmax = np.empty(rec.rows, np.float32)
    which = np.array([srcs.index(src) for src, _ in rowmap])
    rows = np.array([row for _, row in rowmap])
    for k, m in enumerate(srcs):
        sel = which == k
        t[sel], code[sel], rowmax[sel] = z[m + ".trits"][rows[sel]], z[m + ".code"][rows[sel]], z[m + ".rowmax"][rows[sel]]
    return lay.pack_coded(t, code, rowmax, z[srcs[0] + ".table"]).tobytes()


def plan(g, s, opt):
    """Every record of the file, in order, with its offset (the GPU part first). opt: head, groups, ab8, drop."""
    H = s.hidden
    recs = []
    lay = LAYOUTS[opt["layout"]]()
    t1 = lambda rows, cols: lay.size(rows, cols)[0]
    F_T1 = lay.fmt   # (the ternary records' format: the layout's)

    def Tern(name, rows, cols, rowmap):
        size, sc = lay.size(rows, cols)
        return Rec(name, lay.fmt, rows, cols, size, scales=sc, rowmap=rowmap)
    f32 = lambda name, n, src, **kw: Rec(name, F_F32, n, 1, n * 4, make=("f32", src, kw))
    recs.append(Rec("embed", F_T1ROW, s.vocab, H, s.vocab * H // 128 * BLK, gpu=False,
                    make=("raw", "token_embd.weight")))
    recs.append(f32("final_norm", H, "output_norm.weight"))
    layers = [i for i in range(s.n_layers) if i not in opt["drop"]]

    def layer_recs(i):
        P = f"blk.{i}."
        maps = row_maps(s, i)
        out = [f32(f"{i}.attn_norm", H, P + "attn_norm.weight"), f32(f"{i}.mlp_norm", H, P + "post_attention_norm.weight")]
        if s.full(i):
            out.append(f32(f"{i}.q_norm", s.head_dim, P + "attn_q_norm.weight"))
            out.append(f32(f"{i}.k_norm", s.head_dim, P + "attn_k_norm.weight"))
            for k, cols in (("wqkv", H), ("wo", s.n_heads * s.head_dim)):
                out.append(Tern(f"{i}.{k}", len(maps[k]), cols, maps[k]))
        else:
            vd = s.n_vh * s.dv
            out.append(Tern(f"{i}.w_in", len(maps["w_in"]), H, maps["w_in"]))
            conv_n = 2 * s.n_kh * s.dk + vd
            out.append(Rec(f"{i}.conv", F_F32, conv_n, s.conv_k, conv_n * s.conv_k * 4, make=("conv", P + "ssm_conv1d.weight", {})))
            out.append(f32(f"{i}.A", s.n_vh, P + "ssm_a", perm=True))
            out.append(f32(f"{i}.dt_bias", s.n_vh, P + "ssm_dt.bias", perm=True))
            out.append(f32(f"{i}.gnorm", s.dv, P + "ssm_norm.weight"))
            out.append(Tern(f"{i}.wout", H, vd, maps["wout"]))
        for k, cols in (("wgu", H), ("wdown", s.inter)):
            out.append(Tern(f"{i}.{k}", len(maps[k]), cols, maps[k]))
        if not s.full(i):   # alpha | beta last (engine: b + 10)
            n = 2 * s.n_vh
            if opt["ab8"]:
                out.append(Rec(f"{i}.w_ba", F_I8, n, H, n * H + n * 4, scales=n * H, make=("ba", P, {"i8": True})))
            else:
                out.append(Rec(f"{i}.w_ba", F_F16, n, H, n * H * 2, make=("ba", P, {})))
        return out

    for i in layers:
        recs += layer_recs(i)
    packs = None
    if opt.get("slots"):   # (a fixed base + a slot with the chat pack or the code pack)
        assert opt["layout"] == "tl4t13s4" and not opt["groups"], "--slots: tl4t13s4 and no probe groups"
        res, rare, packs = slot_order(s, opt)
        opt["head"] = len(res)   # (model.idx's resident rows: the base and the slot)
    else:
        res, rare = lm_head_order(s, opt["head"], opt["keep"])
    opt["_packs"] = packs
    G = opt["groups"]
    head_rows = len(res) + G
    head_rows_pad = (head_rows + TILE - 1) // TILE * TILE
    recs.append(Tern("lm_head", head_rows, H, [("output.weight", int(t)) for t in res] + [("probe", g) for g in range(G)] +
                     [("zero", 0)] * (head_rows_pad - head_rows)))
    widths = s.sign_widths
    recs.append(Rec("signs", F_SIGNS, len(widths), len(s.signs), len(s.signs) * 4,
                    scales=sum(w << (16 * i) for i, w in enumerate(widths)), make=("signs",)))
    recs.append(Rec("probe_margin", F_F32, G, 1, max(G, 1) * 4, make=("margins",)))
    recs.append(Rec("rare", F_RARE, len(rare), H, len(rare) * H // 128 * BLK, gpu=False, make=("rare",)))
    recs.append(Rec("groups", F_GROUPS, G + 1, 1, (G + 1) * 4, gpu=False, make=("groups",)))
    if packs:   # the two packs of the slot, from its first row a swap rereads, and the code pack's ids
        r0 = packs["base"] + packs["fixed"]
        psize = sum(n for _, n in pack_ranges(lay.size, len(res), r0, H))
        for nm in ("pack_chat", "pack_code"):
            recs.append(Rec(nm, F_PACK, len(res) - r0, H, psize, scales=r0, gpu=False, make=("pack",)))
        recs.append(Rec("code_ids", F_IDS, len(res) - r0, 1, (len(res) - r0) * 4, gpu=False, make=("code_ids",)))
    recs.append(Rec("ids", F_IDS, len(res) + len(rare), 1, (len(res) + len(rare)) * 4, gpu=False, make=("ids",)))
    off = 0
    for r in recs:
        if r.gpu:
            off = (off + ALIGN - 1) // ALIGN * ALIGN
            r.off = off
            off += r.size
    gpu_size = (off + 4095) // 4096 * 4096
    off = gpu_size
    for r in recs:
        if not r.gpu:
            off = (off + 4095) // 4096 * 4096
            r.off = off
            off += r.size
    # the head's rows (sent as 1 + vocab_map... see header): lm_head's record says rows = head + groups
    opt["_ext"] = None
    if opt.get("ext"):   # the left-out layers and lm_head whole, after the file (all of it for the GPU)
        assert not G, "--ext: no probe groups (lm_head whole is in the ids record's order: resident, then rare)"
        assert len(opt["drop"]) <= 4, "--ext: at most 4 layers left out"
        erecs = []
        for i in sorted(opt["drop"]):
            erecs += layer_recs(i)
        ids_all = np.concatenate([res, rare])
        n_all = len(ids_all)
        pad = (n_all + TILE - 1) // TILE * TILE - n_all
        erecs.append(Tern("lm_head_all", n_all + pad, H, [("output.weight", int(t)) for t in ids_all] +
                          [("zero", 0)] * pad))
        e0 = eo = (off + 4095) // 4096 * 4096
        for r in erecs:
            eo = (eo + ALIGN - 1) // ALIGN * ALIGN
            r.off = eo
            eo += r.size
        opt["_ext"] = dict(recs=erecs, off=e0, end=(eo + 4095) // 4096 * 4096, layers=sorted(opt["drop"]),
                           head_rows=n_all)
    opt["_mtp"] = None
    if opt.get("mtp"):   # the MTP head, after the extension
        assert opt["_ext"] and opt["layout"] == "tl4t13s4", "--mtp: with --ext and tl4t13s4"
        m0 = opt["_ext"]["end"]
        mrecs, mend = mtp_plan(s, lay, m0)
        opt["_mtp"] = dict(recs=mrecs, off=m0, end=mend)
    return recs, gpu_size, off, layers, res, rare


def model_idx(s, recs, gpu_size, layers, opt, path):
    """PMT5: the PMDL header (vocab = lm_head's rows in all: the ids record's), "<16I" (engine.c load_index), then
    "<QQIIQI" per record."""
    mask = 0
    for j, i in enumerate(layers):
        mask |= int(s.full(i)) << j
    # (8: the DeltaNet state in fp16; 16: in int8 with a float per 32 values of a row, shaders/q27.cl delta_*_q8)
    ext, mtp = opt.get("_ext"), opt.get("_mtp")
    flags = 1 | 2 | 4 | (16 if opt.get("state8") else 0 if opt["state32"] else 8) | (32 if opt.get("_packs") else 0) | \
        (64 if ext else 0) | (128 if mtp else 0)
    kv = opt.get("kv", (4, 4))
    # the sliding window: its positions, and which full-attention layers take it (bit j: the j-th full-attention layer
    # of the file; only Gated DeltaNet layers can be left out, so j is the same as in the GGUF)
    win, wmask = opt.get("window_size", 0) if opt.get("window") else 0, 0
    for j, i in enumerate(i for i in layers if s.full(i)):
        if i in opt.get("window", ()):
            wmask |= 1 << j
    head = struct.pack("<4s10I2f128sQI", b"PMT5", len(layers), s.hidden, s.inter, s.n_heads, s.n_kv, s.head_dim,
                       recs[-1].rows, MAX_SEQ, EOS, EOS2, s.eps, s.rope_theta, path.encode(), gpu_size, len(recs))
    head += struct.pack("<16I", s.n_kh, s.n_vh, s.dk, s.dv, s.rope_dim, mask & 0xFFFFFFFF, mask >> 32, IM_START, flags,
                        s.had_block, opt["head"], opt["groups"], 11, kv[0] | kv[1] << 8, win, wmask)
    body = b"".join(struct.pack("<QQIIQI", r.off, r.size, r.rows, r.cols, r.scales, r.fmt) for r in recs)
    if ext:   # (64) "PEXT": records, layers, lm_head whole's rows in use, the layers (whole model's numbering), range
        lay4 = (ext["layers"] + [0, 0, 0, 0])[:4]
        body += struct.pack("<4s3I4IQQ", b"PEXT", len(ext["recs"]), len(ext["layers"]), ext["head_rows"], *lay4,
                            ext["off"], ext["end"] - ext["off"])
        body += b"".join(struct.pack("<QQIIQI", r.off, r.size, r.rows, r.cols, r.scales, r.fmt) for r in ext["recs"])
    if mtp:   # (128) "PMTP": records, the section's range in the file
        body += struct.pack("<4sIQQ", b"PMTP", len(mtp["recs"]), mtp["off"], mtp["end"] - mtp["off"])
        body += b"".join(struct.pack("<QQIIQI", r.off, r.size, r.rows, r.cols, r.scales, r.fmt) for r in mtp["recs"])
    return head + body


# ---- making the bytes ---------------------------------------------------------------------------------------------

class Rows:
    """Rows of the GGUF's ternary tensors, as raw block bytes (PTQ1_0; PQ2_0 converted exactly)."""

    def __init__(self, g):
        self.g = g
        self.whole = {}

    def tensor_rows(self, name):
        t = self.g.tensors[name]
        return t.rows, t.cols, (t.cols // 128) * (BLK if t.type == PTQ1_0 else 34)

    def get(self, name, rows):
        """The rows (a sorted or unsorted list) of a tensor; consecutive ones are read together."""
        t = self.g.tensors[name]
        _, cols, rb = self.tensor_rows(name)
        if name in self.whole:
            data = self.whole[name][np.asarray(rows)]
        else:
            rows = list(rows)
            out = np.empty((len(rows), rb), np.uint8)
            order = sorted(range(len(rows)), key=lambda i: rows[i])
            k = 0
            while k < len(order):
                j = k
                while j + 1 < len(order) and rows[order[j + 1]] == rows[order[j]] + 1:
                    j += 1
                r0, n = rows[order[k]], rows[order[j]] - rows[order[k]] + 1
                chunk = np.frombuffer(self.g.read(t, r0 * rb, n * rb), np.uint8).reshape(n, rb)
                for i in range(k, j + 1):
                    out[order[i]] = chunk[rows[order[i]] - r0]
                k = j + 1
            data = out
        if t.type == PQ2_0:
            data = pq2_to_ptq1(data.reshape(-1, 34)).reshape(len(data), -1)
        elif t.type != PTQ1_0:
            raise ValueError(f"{name}: type {t.type} is not ternary PTQ1_0 / PQ2_0")
        return data

    def load(self, name):
        t = self.g.tensors[name]
        self.whole[name] = np.frombuffer(self.g.read(t, 0, t.nbytes), np.uint8).reshape(t.rows, -1)

    def drop(self, name):
        self.whole.pop(name, None)


def matrix_rows(rows, rowmap, H, probes):
    """The rows of an engine matrix from its row map (probe rows from probes, zero rows for padding)."""
    by_src = {}
    for i, (src, r) in enumerate(rowmap):
        by_src.setdefault(src, []).append((i, r))
    out = np.zeros((len(rowmap), H // 128 * BLK), np.uint8)
    for src, lst in by_src.items():
        if src == "zero":
            continue
        if src == "probe":
            for i, r in lst:
                out[i] = probes[r]
            continue
        got = rows.get(src, [r for _, r in lst])
        out[[i for i, _ in lst]] = got
    return out


def f32_of(g, name):
    t = g.tensors[name]
    return np.frombuffer(g.read(t, 0, t.nbytes), np.float32).copy()


def v_perm_index(s, head_dim):
    """grouped row -> tiled row, with numpy reshapes (an independent way of writing gdn_v, for the checks)."""
    rep = s.n_vh // s.n_kh
    tiled = np.arange(s.n_vh * head_dim).reshape(rep, s.n_kh, head_dim)   # tiled[v, k] = row of head v * n_kh + k
    return tiled.transpose(1, 0, 2).reshape(-1)                            # grouped (k, v) order


def make_small(g, s, rec):
    kind = rec.make[0]
    if kind == "f32":
        _, src, kw = rec.make
        a = f32_of(g, src)
        if kw.get("perm"):
            a = a[v_perm_index(s, 1)]
        return a.astype(np.float32).tobytes()
    if kind == "conv":
        a = f32_of(g, rec.make[1]).reshape(-1, s.conv_k)          # [channels][4] (ggml dims (4, channels))
        kd2 = 2 * s.n_kh * s.dk
        a = np.concatenate([a[:kd2], a[kd2:][v_perm_index(s, s.dv)]])
        return a.astype(np.float32).tobytes()
    if kind == "ba":
        P = rec.make[1]
        b = f32_of(g, P + "ssm_beta.weight").reshape(s.n_vh, s.hidden)[v_perm_index(s, 1)]
        a = f32_of(g, P + "ssm_alpha.weight").reshape(s.n_vh, s.hidden)[v_perm_index(s, 1)]
        m = np.concatenate([b, a])
        if rec.make[2].get("i8"):
            sc = np.abs(m).max(axis=1) / 127.0
            sc[sc == 0] = 1.0
            q = np.clip(np.rint(m / sc[:, None]), -127, 127).astype(np.int8)
            return q.tobytes() + sc.astype(np.float32).tobytes()
        return m.astype(np.float16).tobytes()
    raise ValueError(kind)


# ---- lm_head's groups and probes ----------------------------------------------------------------------------------

def dense_rows(blocks, H):
    """(n, H / 128 * 28) PTQ1_0 rows -> (n, H) float32."""
    t, d = ptq1_trits(blocks.reshape(-1, BLK))
    sc = d.view(np.float16).astype(np.float32)
    return (t.astype(np.float32) * sc[:, None]).reshape(-1, H)


def ternarize(v):
    """A float row -> PTQ1_0 blocks: per 128, the scale and trits that minimise the error for that support."""
    v = v.reshape(-1, 128)
    out_t, out_d = np.zeros(v.shape, np.int8), np.zeros(len(v), np.uint16)
    for b in range(len(v)):
        a = np.abs(v[b])
        best = (np.inf, None, None)
        for thr in np.quantile(a, [0.3, 0.5, 0.7, 0.85]):
            t = np.where(a >= thr, np.sign(v[b]), 0).astype(np.int8)
            nz = np.abs(t).sum()
            if not nz:
                continue
            d = float((v[b] * t).sum() / nz)
            err = float(((v[b] - d * t) ** 2).sum())
            if err < best[0]:
                best = (err, t, d)
        if best[1] is not None:
            out_t[b], out_d[b] = best[1], np.float16(best[2]).view(np.uint16)
    return ptq1_encode(out_t, out_d)


def groups_and_probes(rows, s, rare, G, iters=6, seed=0, chunk=16384):
    """The rare rows in G groups by direction (spherical k-means), the rows reordered by group, one probe per group
    (its rows' mean, ternary). Returns (order of the rare ids, first row of each group (G + 1), probe blocks, the
    rare rows dense in the file's order: (rows, order), rows[order[i]] being the i-th).
    The 27B has ~180K rare rows (3.7 GB dense): no normalised copy (a row's length does not change which centroid
    is nearest), sums by chunks, and the order kept as an index rather than a reordered copy."""
    H = s.hidden
    X = dense_rows(rows.get("output.weight", list(map(int, rare))), H)
    inv = 1.0 / np.maximum(np.linalg.norm(X, axis=1), 1e-6).astype(np.float32)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(X), G, replace=False)
    C = X[pick] * inv[pick, None]
    lab = np.zeros(len(X), np.int64)
    for _ in range(iters):
        sums, cnt = np.zeros((G, H), np.float64), np.zeros(G, np.int64)
        for i in range(0, len(X), chunk):
            xc = X[i:i + chunk]
            lab[i:i + chunk] = np.argmax(xc @ C.T, axis=1)
            np.add.at(sums, lab[i:i + chunk], xc * inv[i:i + chunk, None])
            cnt += np.bincount(lab[i:i + chunk], minlength=G)
        for g in range(G):
            if cnt[g]:
                c = sums[g] / cnt[g]
                C[g] = c / max(np.linalg.norm(c), 1e-6)
    order = np.argsort(lab, kind="stable")
    first = np.searchsorted(lab[order], np.arange(G + 1)).astype(np.uint32)
    gsum, gcnt = np.zeros((G, H), np.float64), np.bincount(lab, minlength=G)
    for i in range(0, len(X), chunk):
        np.add.at(gsum, lab[i:i + chunk], X[i:i + chunk])
    probes = np.stack([ternarize((gsum[g] / gcnt[g]).astype(np.float32) if gcnt[g] else np.zeros(H, np.float32))
                       for g in range(G)]).reshape(G, -1)
    return rare[order], first, probes, (X, order)


def calibrate(s, hidden_path, signs5, res_rows_dense, rare_dense, probes, first, safety, chunk=64):
    """Margins per group from measured lm_head inputs (hidden_path: (T, H) floats, primal basis): the most any row of
    the group was above its probe, plus `safety`. rare_dense: (rows, order) from groups_and_probes, or the rows
    already in the file's order. The tokens go by chunks (T x ~180K logits at once would not fit)."""
    xs = np.load(hidden_path, mmap_mode="r")
    R, order = rare_dense if isinstance(rare_dense, tuple) else (rare_dense, None)
    P = dense_rows(probes, s.hidden)
    G = len(first) - 1
    starts = np.asarray(first[:-1], np.int64)
    filled = np.asarray(first[1:]) > np.asarray(first[:-1])
    m = np.full(G, -np.inf, np.float32)
    above = 0
    for t0 in range(0, len(xs), chunk):
        xr = rotate(np.asarray(xs[t0:t0 + chunk], np.float32) * signs5[None, :], s.had_block)
        rl = xr @ R.T                           # (chunk, rare) in R's order
        if order is not None:
            rl = rl[:, order]                   # (the file's order: grouped)
        gmax = np.maximum.reduceat(rl, starts[filled], axis=1)   # (chunk, filled groups): each group's best row
        d = (gmax - (xr @ P.T)[:, filled]).max(axis=0)
        m[filled] = np.maximum(m[filled], d)
        above += int((rl.max(axis=1) > (xr @ res_rows_dense.T).max(axis=1)).sum())
    m = np.where(np.isfinite(m), m + safety, 0).astype(np.float32)
    print(f"calibration: {len(xs)} tokens; a rare row above every resident one in "
          f"{above / max(len(xs), 1) * 100:.2f} % of them; margins {m.min():.2f}..{m.max():.2f}")
    return m


def rotate(x, block):
    """H x per block (normalized Sylvester-Hadamard), rows of x."""
    x = x.copy()
    n = x.shape[1]
    for b0 in range(0, n, block):
        v = x[:, b0:b0 + block]
        h = 1
        while h < block:
            v = v.reshape(len(x), -1, 2, h)
            a, c = v[:, :, 0, :].copy(), v[:, :, 1, :].copy()
            v[:, :, 0, :], v[:, :, 1, :] = a + c, a - c
            v = v.reshape(len(x), block)
            h *= 2
        x[:, b0:b0 + block] = v / np.sqrt(block)
    return x


# ---- the whole conversion ------------------------------------------------------------------------------------------

class InOrder:
    """The records written at their offsets in increasing order, zeros in the gaps, to something that cannot seek (a
    file being made, an FTP upload), keeping the sha256 of all of it."""

    def __init__(self, write):
        self.out, self.pos, self.h = write, 0, hashlib.sha256()

    def write(self, b):
        b = bytes(b)
        self.out(b)
        self.h.update(b)
        self.pos += len(b)

    def goto(self, off):
        if off < self.pos:
            raise ValueError(f"record at {off}, behind what was written ({self.pos})")
        while self.pos < off:
            self.write(bytes(min(off - self.pos, 1 << 20)))


def ftp_list_size(ftp, path):
    """A file's size on the console from LIST (GoldHEN's SIZE stops at 32 bits); -1 if it is not there."""
    lines = []
    try:
        ftp.retrlines(f"LIST {path}", lines.append)
    except Exception:
        return -1
    return int(lines[0].split()[4]) if lines else -1


def ext_append(ftp, path, start, data, sha, reread=True, core_sha=None):
    """The extension (data: the bytes from the file's end, `start`, on) appended to the file on the console, which
    must end at start. Then its size from LIST and (reread) the whole file read back: the sha256 of what was appended
    must be sha, and the sha256 of the file before it is printed (and must be core_sha when given)."""
    have = ftp_list_size(ftp, path)
    if have != start:
        raise IOError(f"{path}: {have} bytes on the console, the extension is appended at {start} (another file, or "
                      f"extended already?)")
    t0 = time.time()
    ftp.storbinary(f"APPE {path}", data, blocksize=1 << 20)
    end = start + data.getbuffer().nbytes
    have = ftp_list_size(ftp, path)
    if have != end:
        raise IOError(f"{path}: {have} bytes after appending, {end} wanted")
    print(f"{path}: {end - start} bytes appended ({time.time() - t0:.0f} s), now {end} bytes", flush=True)
    if reread:
        t0, hc, he, seen = time.time(), hashlib.sha256(), hashlib.sha256(), [0]

        def take(b):
            k = min(max(start - seen[0], 0), len(b))
            hc.update(b[:k])
            he.update(b[k:])
            seen[0] += len(b)
        ftp.retrbinary(f"RETR {path}", take, blocksize=1 << 20)
        if seen[0] != end or he.hexdigest() != sha:
            raise IOError(f"{path}: the extension read back ({seen[0]} bytes, sha256 {he.hexdigest()}) is not what "
                          f"was sent ({sha})")
        if core_sha and hc.hexdigest() != core_sha:
            raise IOError(f"{path}: the file before the extension has sha256 {hc.hexdigest()}, not {core_sha}")
        print(f"{path}: read back whole ({time.time() - t0:.0f} s): the extension the same sha256; the file before it "
              f"{hc.hexdigest()}" + (" (as given)" if core_sha else ""), flush=True)


def ftp_finish(ftp, path, size, sha, reread=True):
    """PATH.part, just sent, checked on the console: its size from LIST (GoldHEN's SIZE stops at 32 bits), with
    reread its sha256 from reading it all back; then renamed to PATH (an older PATH is deleted first)."""
    import ftplib
    lines = []
    ftp.retrlines(f"LIST {path}.part", lines.append)
    got = int(lines[0].split()[4]) if lines else -1
    if got != size:
        raise IOError(f"{path}.part: {got} bytes on the console, {size} sent")
    if reread:
        t0, h = time.time(), hashlib.sha256()
        ftp.retrbinary(f"RETR {path}.part", h.update, blocksize=1 << 20)
        if h.hexdigest() != sha:
            raise IOError(f"{path}.part: sha256 {h.hexdigest()} on the console, {sha} sent")
        print(f"{path}.part: read back, same sha256 ({time.time() - t0:.0f} s)", flush=True)
    try:
        ftp.delete(path)
    except ftplib.error_perm:
        pass
    ftp.rename(f"{path}.part", path)


def ftp_send_file(ftp, local, path, reread=True):
    """A finished file sent as PATH.part, checked (ftp_finish) and renamed; gives the sha256 it had on the PC."""
    h = hashlib.sha256()
    with open(local, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    with open(local, "rb") as f:
        ftp.storbinary(f"STOR {path}.part", f, blocksize=4 << 20)
    ftp_finish(ftp, path, Path(local).stat().st_size, h.hexdigest(), reread)
    return h.hexdigest()


def convert(g, s, opt, out_dir, idx_dir, ftp=None):
    """The weights file, written to out_dir; with ftp (and opt["to_ps4"], the console's path) streamed to the console
    instead as it is made. Gives its sha256. opt["ext_only"]: the extension alone (NAME.ext; on the console, appended
    to the file)."""
    recs, gpu_size, total, layers, res, rare = plan(g, s, opt)
    ext, mtp = opt.get("_ext"), opt.get("_mtp")
    only = bool(opt.get("ext_only") or opt.get("mtp_only"))
    assert ext or not only, "--ext-only needs --ext's plan"
    assert mtp or not opt.get("mtp_only"), "--mtp-only needs --mtp"
    zm = np.load(opt["mtp"], allow_pickle=True) if mtp else None
    # the section written alone (--ext-only, --mtp-only): where the file it is appended to ends, and where it starts
    if opt.get("mtp_only"):
        sec = dict(before=ext["end"], off=mtp["off"], end=mtp["end"], recs=mtp["recs"], suffix=".mtp")
    elif only:
        sec = dict(before=total, off=ext["off"], end=ext["end"], recs=ext["recs"], suffix=".ext")
    else:
        sec = None
    rows = Rows(g)
    G = opt["groups"]
    probes, first, margins, rare_order = np.zeros((0, s.hidden // 128 * BLK), np.uint8), np.zeros(1, np.uint32), \
        np.zeros(0, np.float32), rare
    if G:
        rows.load("output.weight")
        rare_order, first, probes, rare_dense = groups_and_probes(rows, s, rare, G)
        res_dense = dense_rows(rows.get("output.weight", list(map(int, res))), s.hidden)
        margins = calibrate(s, opt["calib"], s.signs[:s.hidden], res_dense, rare_dense, probes, first, opt["safety"])
    lay = LAYOUTS[opt["layout"]]()
    packs = opt.get("_packs")
    head_table = head_bytes = None
    if packs:   # (one 4-bit scale table for the base and both packs: the kernel takes one per matrix)
        rows.load("output.weight")
        ids_all = np.concatenate([res, packs["code"][packs["fixed"]:]])
        _, dd = ptq1_trits(rows.get("output.weight", list(map(int, ids_all))).reshape(-1, BLK))
        head_table = scale_table(dd.view(np.float16).astype(np.float32).reshape(len(ids_all), -1))
    t0 = time.time()
    remote = opt.get("to_ps4")
    if only and ftp is not None:   # (made in memory, then appended to the file on the console in one go)
        import io
        have = ftp_list_size(ftp, remote)
        if have != sec["before"]:
            raise IOError(f"{remote}: {have} bytes on the console, the file this is appended to has {sec['before']}")
        conn = io.BytesIO()
        f, where = InOrder(conn.write), f"ftp:{remote} (extension)"
    elif ftp is not None:
        conn = ftp.transfercmd(f"STOR {remote}.part")
        f, where = InOrder(conn.sendall), f"ftp:{remote}"
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        conn = open(out_dir / (WEIGHTS_NAME + (sec["suffix"] if only else "")), "wb")
        f, where = InOrder(conn.write), str(out_dir / (WEIGHTS_NAME + (sec["suffix"] if only else "")))
    if only:   # (its offsets are the whole file's; on the console, from the file's end: zeros up to the section)
        f.pos = sec["before"] if ftp is not None else sec["off"]
    todo = sec["recs"] if only else sorted(recs, key=lambda r: r.off) + (ext["recs"] if ext else []) + \
        (mtp["recs"] if mtp else [])
    try:
        for r in todo:
            f.goto(r.off)
            if r.make and r.make[0] == "mtp":
                f.write(mtp_make(r, zm, s, lay))
            elif r.fmt in TERNARY_FMTS:
                for src in {s_ for s_, _ in r.rowmap if s_ not in ("probe", "zero")}:
                    rows.load(src)
                mr = matrix_rows(rows, r.rowmap, s.hidden if r.cols == s.hidden else r.cols, probes)
                table = head_table if (packs and r.name == "lm_head") else s4_table_of(r.rowmap)
                data = lay.pack(mr, r.cols, table) if getattr(lay, "named", False) else lay.pack(mr, r.cols)
                assert len(data) == r.size, (r.name, len(data), r.size)
                if packs and r.name == "lm_head":
                    head_bytes = data
                for src in {s_ for s_, _ in r.rowmap if s_ not in ("probe", "zero")}:
                    if src != "output.weight":
                        rows.drop(src)
                f.write(data.tobytes())
            elif r.fmt == F_T1ROW:
                t = g.tensors["token_embd.weight"]
                for o in range(0, t.nbytes, 64 << 20):
                    f.write(g.read(t, o, min(64 << 20, t.nbytes - o)))
            elif r.fmt == F_RARE:
                f.write(rows.get("output.weight", list(map(int, rare_order))).tobytes())
            elif r.fmt == F_GROUPS:
                f.write(first.astype(np.uint32).tobytes() if G else struct.pack("<I", len(rare)))
            elif r.fmt == F_PACK:   # the slot's rows of lm_head with this pack: codes, 4-bit scales, row floats
                full = head_bytes
                if r.name == "pack_code":
                    code_map = [("output.weight", int(t)) for t in np.concatenate([res[:packs["base"]], packs["code"]])]
                    mr = matrix_rows(rows, code_map, s.hidden, probes)
                    full = lay.pack(mr, s.hidden, head_table)
                for a, n in pack_ranges(lay.size, len(res), r.scales, s.hidden):
                    f.write(full[a:a + n].tobytes())
            elif r.name == "code_ids":
                f.write(packs["code"][packs["fixed"]:].astype(np.uint32).tobytes())
            elif r.fmt == F_IDS:
                f.write(np.concatenate([res, rare_order]).astype(np.uint32).tobytes())
            elif r.fmt == F_SIGNS:
                f.write(s.signs.astype(np.float32).tobytes())
            elif r.name == "probe_margin":
                f.write(margins.astype(np.float32).tobytes() if G else bytes(4))
            else:
                f.write(make_small(g, s, r))
            if f.pos != r.off + r.size:
                raise ValueError(f"{r.name}: {f.pos - r.off} bytes written, {r.size} planned")
            print(f"{r.name}: {r.size / 2**20:.1f} MiB ({time.time() - t0:.0f} s)", flush=True)
        f.goto(sec["end"] if only else mtp["end"] if mtp else ext["end"] if ext else total)   # (zeros between sections)
    finally:
        if not (only and ftp is not None):
            conn.close()
    sha = f.h.hexdigest()
    total = mtp["end"] if mtp and not opt.get("ext_only") else ext["end"] if ext else total
    if ftp is not None and only:
        conn.seek(0)
        new = opt.get("ftp_new")   # (the first connection sat idle while the section was made)
        ext_append(new() if new else ftp, remote, sec["before"], conn, sha, opt.get("reread", True), opt.get("core_sha"))
    elif ftp is not None:
        ftp.voidresp()
        ftp_finish(ftp, remote, total, sha, opt.get("reread", True))
    idx_dir = Path(idx_dir)
    idx_dir.mkdir(parents=True, exist_ok=True)
    (idx_dir / "model.idx").write_bytes(model_idx(s, recs, gpu_size, layers, opt, remote or "/data/" + WEIGHTS_NAME))
    print(f"{where}: {total} bytes (GPU part {gpu_size / 2**20:.1f} MiB), sha256 {sha}")
    return sha


# ---- the check on slices ------------------------------------------------------------------------------------------

def verify(g, s, opt, tiles_per_matrix=2):
    """Builds a few tiles of every kind of ternary matrix (the same code as convert) from rows fetched by range, then
    checks them two ways: (1) the tile's bytes, laid out back as rows, are the GGUF's rows the row map names, byte for
    byte; (2) every weight decoded from the tile with the kernels' trit formula equals the one decoded from the GGUF
    with an independent decoder, at the source position computed again with numpy reshapes. Then the small tensors
    (permutations, fp16), embedding rows, and model.idx's layout."""
    recs, gpu_size, total, layers, res, rare = plan(g, s, opt)
    rows = Rows(g)
    lay = LAYOUTS[opt["layout"]]()
    rng = np.random.default_rng(1)
    fails = checks = 0

    def ok(c, what):
        nonlocal fails, checks
        checks += 1
        if not c:
            fails += 1
            print("FAIL:", what)

    # the kernels' trit formula against the independent decoder, for every byte value
    for q in range(256):
        T = q * 243 >> 8
        ok(all(kernel_trit(q, n) == (T // 3 ** (4 - n)) % 3 - 1 for n in range(5)) or q * 243 % 256 > 255, f"byte {q}")
    full_i = next(i for i in layers if s.full(i))
    gdn_i = next(i for i in layers if not s.full(i))
    seen = set()
    for r in recs:
        if r.fmt not in TERNARY_FMTS:
            continue
        kind = r.name.split(".")[-1]
        layer_kind = (kind, "head" if r.name == "lm_head" else ("full" if s.full(int(r.name.split(".")[0])) else "gdn"))
        if r.name != "lm_head" and int(r.name.split(".")[0]) not in (full_i, gdn_i, layers[-1]):
            continue
        n_tiles = r.rows // TILE
        picks = sorted({0, n_tiles - 1, *rng.integers(0, n_tiles, tiles_per_matrix).tolist()})
        if r.name == "lm_head":
            picks = sorted({0, len(res) // TILE - 1, *rng.integers(0, len(res) // TILE, tiles_per_matrix).tolist()})
        for tile in picks:
            rm = r.rowmap[tile * TILE:(tile + 1) * TILE]
            if any(src in ("probe", "zero") for src, _ in rm):
                continue
            built = lay.pack(matrix_rows(rows, rm, r.cols, None), r.cols)
            nb = r.cols // 128
            src_rows = np.stack([np.frombuffer(g.read(g.tensors[src], sr * nb * BLK, nb * BLK), np.uint8)
                                 for src, sr in rm])
            st, sd = ptq1_trits(src_rows.reshape(-1, BLK))
            st, sd = st.reshape(TILE, nb, 128), sd.reshape(TILE, nb)
            for src, _ in rm:
                ok(g.tensors[src].type == PTQ1_0, f"{src}: type {g.tensors[src].type}")
            if lay.back is None:   # (a layout that re-encodes: its weights against the source's, all of the tile)
                wt, wd = lay.weights(built, TILE, r.cols)
                sf = sd.view(np.float16).astype(np.float32)
                ok(np.array_equal(wt.reshape(TILE, nb, 128), st), f"{r.name} tile {tile}: trits ({lay.name})")
                if lay.name.endswith("s4"):   # 4-bit scales: the row's largest times the nearest multiplier (log)
                    nz = (sf > 0) & (np.abs(st).sum(axis=2) > 0)
                    lt = np.log(scale_table(sf).astype(np.float64))
                    smax = sf.max(axis=1, keepdims=True)
                    with np.errstate(divide="ignore"):
                        near = np.abs(np.log(sf / smax)[..., None] - lt).argmin(axis=2)
                    want = (smax * np.exp(lt)[near]).astype(np.float32)
                    ok(np.allclose(wd[nz], want[nz], rtol=1e-6, atol=0),
                       f"{r.name} tile {tile}: scales = the row's largest x the nearest multiplier ({lay.name})")
                elif lay.lossy:   # 8-bit scales: within half a step (the row's largest / 510) of the source's
                    step = sf.max(axis=1, keepdims=True) / 255
                    ok(np.all(np.abs(wd - sf) <= step * 0.5 * (1 + 1e-5) + 1e-12),
                       f"{r.name} tile {tile}: scales within half a step ({lay.name})")
                else:
                    ok(np.array_equal(wd, sf), f"{r.name} tile {tile}: scales ({lay.name})")
                seen.add(layer_kind)
                continue
            # (1) byte for byte
            back = lay.back(built, r.cols)
            for j, (src, sr) in enumerate(rm):
                t = g.tensors[src]
                rb = t.cols // 128 * BLK
                ok(back[j].tobytes() == g.read(t, sr * rb, rb), f"{r.name} tile {tile} row {j}: bytes")
            # (2) weights: the kernels' decode of the tile vs the independent decode of the source rows
            dw = np.frombuffer(built.tobytes(), np.uint32).reshape(nb, 7, TILE)
            for b in rng.choice(nb, min(nb, 4), replace=False):
                by = dw[b].T.copy().view(np.uint8).reshape(TILE, 28)   # (row, 28 bytes)
                kt = np.zeros((TILE, 128), np.int8)
                for m in range(16):
                    for n in range(5):
                        kt[:, m + 16 * n] = kernel_trit(by[:, m].astype(np.int64), n)
                for m in range(8):
                    for n in range(5):
                        kt[:, 80 + m + 8 * n] = kernel_trit(by[:, 16 + m].astype(np.int64), n)
                for h in range(2):
                    for n in range(4):
                        kt[:, 120 + h + 2 * n] = kernel_trit(by[:, 24 + h].astype(np.int64), n)
                kd = by[:, 26].astype(np.uint16) | by[:, 27].astype(np.uint16) << 8
                ok(np.array_equal(kt, st[:, b]), f"{r.name} tile {tile} block {b}: trits")
                ok(np.array_equal(kd, sd[:, b]), f"{r.name} tile {tile} block {b}: scales")
            seen.add(layer_kind)
    # the row maps against numpy's reshapes: GDN value rows, q / gate split
    vi = v_perm_index(s, s.dv)
    ok(all(gdn_v(s, j, s.dv) == vi[j] for j in range(len(vi))), "GDN value rows")
    m = row_maps(s, full_i)["wqkv"]
    qg = np.arange(s.n_heads * 2 * s.head_dim).reshape(s.n_heads, 2, s.head_dim)
    ok([r for _, r in m[:s.n_heads * s.head_dim]] == qg[:, 0].reshape(-1).tolist(), "q rows")
    ok([r for _, r in m[-s.n_heads * s.head_dim:]] == qg[:, 1].reshape(-1).tolist(), "gate rows")
    # small tensors: permutations and fp16
    P = f"blk.{gdn_i}."
    for r in recs:
        if r.name.startswith(f"{gdn_i}.") and r.fmt in (F_F32, F_F16, F_I8):
            data = make_small(g, s, r)
            ok(len(data) == r.size, f"{r.name}: size")
            if r.name.endswith(".A"):
                src = f32_of(g, P + "ssm_a")
                ok(np.array_equal(np.frombuffer(data, np.float32), src[v_perm_index(s, 1)]), "A permuted")
            if r.name.endswith(".w_ba") and r.fmt == F_F16:
                b = f32_of(g, P + "ssm_beta.weight").reshape(s.n_vh, -1)
                got = np.frombuffer(data, np.float16).reshape(2 * s.n_vh, -1)
                k, v = 5, 2   # key head 5, its 3rd value head: grouped row k * rep + v, tiled v * n_kh + k
                rep = s.n_vh // s.n_kh
                ok(np.array_equal(got[k * rep + v], b[v * s.n_kh + k].astype(np.float16)), "beta row permuted, fp16")
            if r.name.endswith(".conv"):
                c = f32_of(g, P + "ssm_conv1d.weight").reshape(-1, s.conv_k)
                got = np.frombuffer(data, np.float32).reshape(-1, s.conv_k)
                kd2 = 2 * s.n_kh * s.dk
                ok(np.array_equal(got[:kd2], c[:kd2]), "conv q, k channels")
                ok(np.array_equal(got[kd2 + 7], c[kd2 + gdn_v(s, 7, s.dv)]), "conv v channel permuted")
    # embedding rows: as the GGUF has them
    t = g.tensors["token_embd.weight"]
    rb = t.cols // 128 * BLK
    ok(t.type == PTQ1_0 and recs[0].size == t.nbytes, "embedding size")
    ok(recs[0].size // recs[0].rows == rb == 1120 * s.hidden // 5120, "embedding row bytes")
    # model.idx: records do not overlap, GPU part first and aligned
    spans = sorted((r.off, r.off + r.size, r.name) for r in recs)
    ok(all(a[1] <= b[0] for a, b in zip(spans, spans[1:])), "records overlap")
    ok(all(r.off % ALIGN == 0 for r in recs) and all((r.off >= gpu_size) == (not r.gpu) for r in recs), "alignment")
    idx = model_idx(s, recs, gpu_size, layers, opt, "/data/" + WEIGHTS_NAME)
    ok(len(idx) == 256 + 36 * len(recs), "model.idx length")
    kinds = sorted(seen)
    print(f"verified tiles of: {', '.join(f'{k} ({w})' for k, w in kinds)}")
    print(f"{checks - fails} of {checks} checks passed; fetched {getattr(g.src, 'fetched', 0) / 2**20:.1f} MiB")
    return fails


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    arg = lambda k, d=None: next((a.split("=", 1)[1] for a in sys.argv if a.startswith(f"--{k}=")), d)
    g = Gguf(open_source(arg("gguf"), arg("cache")), {PTQ1_0: (128, BLK), PQ2_0: (128, 34)})
    s = Shape(g)
    if arg("s4-tables"):   # the cloud's 4-bit scale tables (a folder of scale4_lv.npy + names, or an .npz)
        load_s4_tables(arg("s4-tables"))
    opt = dict(head=int(arg("head", 65536)), groups=int(arg("groups", 0)) if arg("calib") else 0, calib=arg("calib"),
               safety=float(arg("safety", 1.0)), ab8="--ab8" in sys.argv, state32="--state32" in sys.argv,
               state8="--state8" in sys.argv, slots=arg("slots"),
               drop={int(x) for x in arg("drop", "").split(",") if x}, layout=arg("layout", "t1"),
               kv=tuple(int(x) for x in arg("kv", "4,4").split(",")),
               window={int(x) for x in arg("window", "").split(",") if x}, window_size=int(arg("window-size", 2048)),
               keep=arg("keep", str(HERE / "vocab_order_27b.npy")),   # (the 27B's own frequency order: lm_head_order)
               ext="--ext" in sys.argv or "--ext-only" in sys.argv or bool(arg("mtp")),
               ext_only="--ext-only" in sys.argv, mtp=arg("mtp"), mtp_only="--mtp-only" in sys.argv)
    if opt["mtp_only"] and not opt["mtp"]:
        sys.exit("--mtp-only needs --mtp=FILE.npz")
    if arg("groups") and not arg("calib"):
        print("--groups needs --calib (measured hidden states): without margins there are no probes")
    # Only Gated DeltaNet layers: without one of the 16 full-attention layers the long context breaks (measured in the
    # cloud: recall at 16K 5 of 18 with layer 15 left out, 18 of 18 without dropping it). Cheapest to drop, by the KL
    # each one costs: 14, 13, 16, 17, 32, 29, 12, 28.
    if any(not 0 <= i < s.n_layers or s.full(i) for i in opt["drop"]):
        sys.exit("--drop: Gated DeltaNet layers only (i % 4 != 3); without a full-attention layer the long context breaks")
    if any(not 0 <= i < s.n_layers or not s.full(i) for i in opt["window"]):
        sys.exit("--window: full-attention layers only (i % 4 == 3)")
    if opt["window"] and (opt["window_size"] < 64 or opt["window_size"] % 64):
        sys.exit("--window-size: a multiple of 64 (the attention's tiles)")
    if opt["kv"] not in ((4, 4), (3, 3), (2, 3)):
        sys.exit("--kv: 4,4 or 3,3 or 2,3 (bits of the cache's k and v)")
    if (opt["head"] + opt["groups"]) % TILE:
        sys.exit(f"--head + --groups must be a multiple of {TILE} (the kernels work on tiles of {TILE} rows)")
    if "--verify" in sys.argv:
        sys.exit(1 if verify(g, s, opt) else 0)
    if "--idx-only" in sys.argv:
        recs, gpu_size, total, layers, _, _ = plan(g, s, opt)
        out = Path(arg("idx-out", str(HERE.parent / "chat" / "assets_27b")))
        out.mkdir(parents=True, exist_ok=True)
        (out / "model.idx").write_bytes(model_idx(s, recs, gpu_size, layers, opt, "/data/" + WEIGHTS_NAME))
        print(f"model.idx: {len(recs)} records, {len(layers)} layers, GPU part {gpu_size / 2**20:.1f} MiB, file "
              f"{total / 2**20:.1f} MiB, lm_head {opt['head']} rows + {opt['groups']} probes")
        return
    if arg("to-ps4"):   # to the console: streamed, or through a file deleted once the console has it checked
        sys.path.insert(0, str(HERE.parent))
        import build
        remote = arg("to-ps4")
        if not remote.startswith("/data/") or len(remote.encode()) >= 128:
            sys.exit("--to-ps4: a path under /data/, under 128 bytes (model.idx keeps it)")
        opt.update(to_ps4=remote, reread="--no-reread" not in sys.argv)
        idx_out = Path(arg("idx-out", str(HERE.parent / "chat" / "assets_27b")))
        if arg("via-file") and (opt["ext_only"] or opt["mtp_only"]):
            sys.exit("--ext-only --to-ps4: appended straight to the file on the console (no --via-file)")
        if opt["ext_only"] or opt["mtp_only"]:   # (--core-sha: the sha256 of the file before, checked on the read back)
            opt.update(ftp_new=lambda: build.ps4_ftp(timeout=120), core_sha=arg("core-sha"))
        if arg("via-file"):
            tmp = Path(arg("via-file"))
            sha = convert(g, s, opt, tmp, idx_out)
            ftp = build.ps4_ftp(timeout=120)
            if ftp_send_file(ftp, tmp / WEIGHTS_NAME, remote, opt["reread"]) != sha:
                sys.exit(f"{tmp / WEIGHTS_NAME}: changed on the disk before it was sent")
            (tmp / WEIGHTS_NAME).unlink()
            print(f"{remote}: on the console, checked; {tmp / WEIGHTS_NAME} deleted")
        else:
            ftp = build.ps4_ftp(timeout=120)
            convert(g, s, opt, None, idx_out, ftp=ftp)
        try:
            ftp.quit()
        except Exception:   # (--ext-only: this connection sat idle while the extension was made and read back)
            pass
        return
    out = Path(arg("out", str(HERE.parent / "models")))
    convert(g, s, opt, out, Path(arg("idx-out", str(out))))


if __name__ == "__main__":
    main()
