"""Ternary weights for the 27B on the PS4's GPU: the layouts read by shaders/tern.h, and numpy references.

Formats (shaders/tern.h explains the kernels):
  tl4  lookup-table layout, groups of 4 columns, 32 codes per row and block of 128 columns:
         cb6  6-bit codes into a codebook of 64 patterns (values in -2..2; 1.5 bits a weight + the scale)
         t7   7-bit codes, the 81 patterns of 4 trits (exact ternary; 1.75 bits a weight + the scale)
         t13  the 81-pattern codes by pairs in 13 bits (exact ternary; 1.625 bits a weight + the scale)
       pack_tl4(codes, E, cbw) -> the code words; scales: pack_scales_tl4(s) (fp16) or pack_scales_u8(s) (a byte
       per (row, block) times a float per row) or pack_scales_u4(s, table) (a nibble, a 16-entry table); tl4_geometry(...) -> the dispatch of a matrix
  t2s  the SWAR layout (2 bits a trit, two rows a word; 2 bits a weight + the scale): pack_t2s(trits, s)

Activations: had_q8_ref(x, ...) = what the had_q8 kernel computes (the same float32 operations in the same order):
the blockwise Walsh-Hadamard rotation (blocks of 1024, normalised), the signs, an optional permutation and
int8 quantization with a scale per 128 columns.

References: ref_int(W, x8) gives the exact integer dot products per (token, row, block); ref_y(...) the float result.
"""

import numpy as np

BIAS = 508                  # T_BIAS in tern.h


# ---- patterns and codes -----------------------------------------------------------------------------------------

def patterns_t7():
    """[81][4] int8: pattern e = the trits t_k with e = sum (t_k + 1) * 3**k."""
    e = np.arange(81)
    return np.stack([(e // 3 ** k) % 3 - 1 for k in range(4)], axis=1).astype(np.int8)


def codes_t7(trits):
    """Ternary weights [M][K] (-1/0/1) -> t7 codes [M][K/4] (uint8)."""
    t = trits.reshape(trits.shape[0], -1, 4).astype(np.int64) + 1
    return (t[..., 0] + 3 * t[..., 1] + 9 * t[..., 2] + 27 * t[..., 3]).astype(np.uint8)


def codebook_example(rng):
    """A stand-in for the cb6 codebook (the real one comes from the cloud quantization): the zero pattern and 63
    others drawn from the 80 non-zero patterns of 4 trits. [64][4] int8, pattern 0 = zero."""
    allp = patterns_t7()
    nz = [p for p in allp if np.any(p)]
    pick = rng.choice(len(nz), 63, replace=False)
    return np.concatenate([np.zeros((1, 4), np.int8), np.array([nz[i] for i in pick], np.int8)])


def codebook_half_example(rng):
    """A stand-in codebook in half units ({-1, -1/2, 0, 1/2, 1} stored x2 as -2..2, the scale halved): zero, the two
    extremes (all +2, all -2: the tables' largest sums) and 61 random patterns. [64][4] int8."""
    rest = rng.integers(-2, 3, (61, 4))
    return np.concatenate([np.zeros((1, 4)), np.full((1, 4), 2), np.full((1, 4), -2), rest]).astype(np.int8)


def weights_from_codes(codes, patterns):
    """Codes [M][K/4] -> trits [M][K] (int8)."""
    return patterns[codes.astype(np.int64)].reshape(codes.shape[0], -1)


# ---- tl4 layout ---------------------------------------------------------------------------------------------------

def tl4_dwords(cbw):
    """Code dwords per row and block (t13: 6.5, kept by pairs of blocks)."""
    return {6: 6, 7: 7, 13: 6.5}[cbw]


def tl4_geometry(rows, nt, waves=8, rpl=1, target_groups=36, max_split=8):
    """(groups, threads, split) for one tl4 matrix: groups = ceil(tiles / (waves * rpl)) * split; split-K (with
    tern_sum) when there are too few row groups to fill the GPU's 18 compute units twice."""
    tiles = (rows + 63) // 64
    rg = (tiles + waves * rpl - 1) // (waves * rpl)
    split = 1 if rg >= target_groups else min(max_split, -(-target_groups // rg))
    return rg * split, 64 * waves, split


def pack_tl4(codes, E, cbw, skew=True):
    """Codes [M][K/4] (pattern index of each group of 4 columns) -> uint32 words in the tl4 layout:
    [tile][block][plane A: 64 x 4 | plane B: 64 x 2 | (cbw 7) plane C: 64 x 1] (rows padded to 64 with code 0).
    Position s of a row's stream (lane l, l' = l % 32) holds group (s + l') % 32 as (e - [s + l' >= 32]) % E;
    skew=False (the kernels' "_ns" variants): group s as e."""
    M, G = codes.shape
    assert G % 32 == 0 and int(codes.max()) < E and cbw in (6, 7, 13)
    assert E <= (1 << cbw) if cbw != 13 else E == 81
    nb, ntiles = G // 32, (M + 63) // 64
    c = np.zeros((ntiles * 64, G), np.int64)
    c[:M] = codes
    c = c.reshape(ntiles * 64, nb, 32)
    lp = (np.arange(ntiles * 64) % 64 % 32)[:, None] * int(skew)           # l' per row (0: no skew)
    s = np.arange(32)[None, :]
    g = (s + lp) % 32                                                       # [rows][32] group at position s
    wrap = (s + lp >= 32).astype(np.int64)
    q = (np.take_along_axis(c, np.broadcast_to(g[:, None, :], c.shape), axis=2) - wrap[:, None, :]) % E
    if cbw == 13:
        return _pack_t13(q, ntiles, nb)
    cw = tl4_dwords(cbw)
    words = np.zeros((ntiles * 64, nb, cw + 1), np.uint64)                  # one spare word for the carries
    for p in range(32):
        bit = cbw * p
        i, o = bit // 32, bit % 32
        words[:, :, i] |= (q[:, :, p].astype(np.uint64) << np.uint64(o)) & np.uint64(0xFFFFFFFF)
        if o + cbw > 32:
            words[:, :, i + 1] |= q[:, :, p].astype(np.uint64) >> np.uint64(32 - o)
    words = words[:, :, :cw].astype(np.uint32).reshape(ntiles, 64, nb, cw).transpose(0, 2, 1, 3)  # [t][b][l][w]
    planes = [words[..., 0:4].reshape(ntiles, nb, 256), words[..., 4:6].reshape(ntiles, nb, 128)]
    if cw == 7:
        planes.append(words[..., 6].reshape(ntiles, nb, 64))
    return np.ascontiguousarray(np.concatenate(planes, axis=2))


def _pack_t13(q, ntiles, nb):
    """Positions' codes q [rows][nb][32] -> t13 words [tile][pair of blocks][3 x 64 x 4 | 64]: 16 pairs
    c = q[2p] + 81 q[2p + 1] in 13 bits, block 2u at bits 0..207 and block 2u + 1 at 208..415 of 13 dwords."""
    assert nb % 2 == 0, "t13 keeps blocks by pairs: columns must be a multiple of 256"
    rows = ntiles * 64
    c = (q[:, :, 0::2] + 81 * q[:, :, 1::2]).reshape(rows, nb // 2, 2 * 16)      # 32 pairs per unit
    words = np.zeros((rows, nb // 2, 14), np.uint64)
    for p in range(32):
        bit = 208 * (p // 16) + 13 * (p % 16)
        i, o = bit // 32, bit % 32
        words[:, :, i] |= (c[:, :, p].astype(np.uint64) << np.uint64(o)) & np.uint64(0xFFFFFFFF)
        if o + 13 > 32:
            words[:, :, i + 1] |= c[:, :, p].astype(np.uint64) >> np.uint64(32 - o)
    words = words[:, :, :13].astype(np.uint32).reshape(ntiles, 64, nb // 2, 13).transpose(0, 2, 1, 3)
    planes = [words[..., 0:4].reshape(ntiles, nb // 2, 256), words[..., 4:8].reshape(ntiles, nb // 2, 256),
              words[..., 8:12].reshape(ntiles, nb // 2, 256), words[..., 12].reshape(ntiles, nb // 2, 64)]
    return np.ascontiguousarray(np.concatenate(planes, axis=2))


def _unpack_t13(packed, ntiles, nb):
    """Inverse of _pack_t13: -> positions' codes q [rows][nb][32]."""
    w = np.zeros((ntiles, nb // 2, 64, 14), np.uint64)
    for k in range(3):
        w[..., 4 * k:4 * k + 4] = packed[:, :, 256 * k:256 * (k + 1)].reshape(ntiles, nb // 2, 64, 4)
    w[..., 12] = packed[:, :, 768:832]
    w = w.transpose(0, 2, 1, 3).reshape(ntiles * 64, nb // 2, 14)
    q = np.zeros((ntiles * 64, nb // 2, 2, 32), np.int64)
    for p in range(32):
        bit = 208 * (p // 16) + 13 * (p % 16)
        i, o = bit // 32, bit % 32
        v = (w[:, :, i] >> np.uint64(o)) | (w[:, :, i + 1] << np.uint64(32 - o))
        c = (v & np.uint64(8191)).astype(np.int64)
        e1 = (c * 6473) >> 19
        q[:, :, p // 16, 2 * (p % 16)] = c - 81 * e1
        q[:, :, p // 16, 2 * (p % 16) + 1] = e1
    return q.reshape(ntiles * 64, nb, 32)


def unpack_tl4(packed, M, G, E, cbw, skew=True):
    """Inverse of pack_tl4 (checks the layout): -> codes [M][G]."""
    ntiles = packed.shape[0]
    nb = G // 32
    if cbw == 13:
        q = _unpack_t13(packed, ntiles, nb)
        return _unskew(q, ntiles, G, E, skew)[:M]
    cw = tl4_dwords(cbw)
    w = np.zeros((ntiles, nb, 64, cw + 1), np.uint64)
    w[..., 0:4] = packed[:, :, 0:256].reshape(ntiles, nb, 64, 4)
    w[..., 4:6] = packed[:, :, 256:384].reshape(ntiles, nb, 64, 2)
    if cw == 7:
        w[..., 6] = packed[:, :, 384:448]
    w = w.transpose(0, 2, 1, 3).reshape(ntiles * 64, nb, cw + 1)
    q = np.zeros((ntiles * 64, nb, 32), np.int64)
    for p in range(32):
        bit = cbw * p
        i, o = bit // 32, bit % 32
        v = (w[:, :, i] >> np.uint64(o)) | (w[:, :, i + 1] << np.uint64(32 - o))
        q[:, :, p] = (v & np.uint64((1 << cbw) - 1)).astype(np.int64)
    return _unskew(q, ntiles, G, E, skew)[:M]


def _unskew(q, ntiles, G, E, skew):
    lp = (np.arange(ntiles * 64) % 32)[:, None] * int(skew)
    s = np.arange(32)[None, :]
    wrap = (s + lp >= 32).astype(np.int64)
    e = (q + wrap[:, None, :]) % E
    g = (s + lp) % 32
    out = np.zeros_like(e)
    np.put_along_axis(out, np.broadcast_to(g[:, None, :], e.shape), e, axis=2)
    return out.reshape(ntiles * 64, G)


def pack_scales_tl4(s):
    """Scales [M][nb] -> fp16 [tile][block][64] (rows padded with 0)."""
    M, nb = s.shape
    ntiles = (M + 63) // 64
    p = np.zeros((ntiles * 64, nb), np.float16)
    p[:M] = s
    return np.ascontiguousarray(p.reshape(ntiles, 64, nb).transpose(0, 2, 1))


def pack_scales_u8(s):
    """Scales [M][nb] -> (bytes [tile][block][64] uint8, srow float32 [tiles * 64]) with s ~ srow[row] * byte:
    srow = the row's largest scale / 255, byte = round(s / srow) in 1..255 (0 for a zero scale)."""
    M, nb = s.shape
    ntiles = (M + 63) // 64
    s64 = np.zeros((ntiles * 64, nb), np.float64)
    s64[:M] = np.asarray(s, np.float64)
    smax = np.abs(s64).max(axis=1)
    srow = (smax / 255).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        b = np.where(srow[:, None] > 0, np.rint(s64 / srow[:, None].astype(np.float64)), 0)
    b = np.clip(b, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(b.reshape(ntiles, 64, nb).transpose(0, 2, 1)), srow


def scales_from_u8(packed, srow, M):
    """What the kernel multiplies by: [M][nb] float32 = byte * srow (inverse view of pack_scales_u8)."""
    ntiles, nb = packed.shape[0], packed.shape[1]
    b = packed.transpose(0, 2, 1).reshape(ntiles * 64, nb).astype(np.float32)
    return (b * srow[:, None])[:M]


def scale_table_example():
    """16 multipliers for 4-bit scales (stand-in for the cloud's k-means levels): 2^(-k/10) for k = 15..0, so the
    last is 1 (the row's largest scale) and the first 0.35."""
    return (2.0 ** (-(15 - np.arange(16)) / 10)).astype(np.float32)


def table_from_log2(levels):
    """The cloud's 4-bit scale levels (log2 of s / smax, ascending, k-means per tensor) -> the 16 multipliers the
    kernel takes: 2^level (the top one is just under 1: few blocks reach a row's largest scale)."""
    return np.exp2(np.asarray(levels, np.float64)).astype(np.float32)


def pack_scales_u4(s, table):
    """Scales [M][nb] (nb even) and the tensor's 16 multipliers -> (bytes [tile][nb/2][64] uint8: block 2u in the
    low nibble, 2u + 1 in the high one; srow float32 [tiles * 64 + 16]: each row's largest scale, then the table).
    The kernel's scale is srow[row] * table[nibble]; the nibble is the nearest multiplier in log terms."""
    M, nb = s.shape
    assert nb % 2 == 0
    ntiles = (M + 63) // 64
    s64 = np.zeros((ntiles * 64, nb), np.float64)
    s64[:M] = np.asarray(s, np.float64)
    smax = np.abs(s64).max(axis=1)
    lt = np.log(np.asarray(table, np.float64))
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.log(np.where(smax[:, None] > 0, np.abs(s64) / smax[:, None], 1.0))
    code = np.abs(r[:, :, None] - lt[None, None, :]).argmin(axis=2).astype(np.uint8)
    pair = code[:, 0::2] | (code[:, 1::2] << 4)
    packed = np.ascontiguousarray(pair.reshape(ntiles, 64, nb // 2).transpose(0, 2, 1))
    srow = np.concatenate([smax.astype(np.float32), np.asarray(table, np.float32)])
    return packed, srow


def scales_from_u4(packed, srow, M):
    """What the kernel multiplies by: [M][nb] float32 = srow[row] * table[nibble]."""
    ntiles, half = packed.shape[0], packed.shape[1]
    b = packed.transpose(0, 2, 1).reshape(ntiles * 64, half)
    code = np.stack([b & 15, b >> 4], axis=2).reshape(ntiles * 64, 2 * half)
    table = srow[ntiles * 64:]
    return (srow[:ntiles * 64, None] * table[code])[:M].astype(np.float32)


# ---- coarse lm_head (1 bit a weight, shaders/tern.h section 5) ---------------------------------------------------

def pack_t1(bits, alpha):
    """bits [M][D] (1 = +1, 0 = -1), alpha [M] -> (uint32 words [tile][D/128][64][4], fp16 alpha padded to tiles).
    Word k of chunk q of row r holds columns 128q + 32k .. + 31, bit j = column 128q + 32k + j."""
    M, D = bits.shape
    assert D % 128 == 0
    nt = (M + 63) // 64
    b = np.zeros((nt * 64, D), np.uint64)
    b[:M] = bits
    words = (b.reshape(nt * 64, D // 32, 32) << np.arange(32, dtype=np.uint64)).sum(axis=2).astype(np.uint32)
    words = words.reshape(nt, 64, D // 128, 4).transpose(0, 2, 1, 3)
    a = np.zeros(nt * 64, np.float16)
    a[:M] = alpha
    return np.ascontiguousarray(words), a


def t1_planes_ref(x8, dx, D, np_):
    """What t1_planes computes: (xq [D] int, sg, sum) with xq = rint(x8 * dx_b / sg), sg = max dx * 127 / qmax."""
    x8 = np.asarray(x8, np.int64)[:D]
    dx = np.asarray(dx, np.float32)[:D // 128]
    qmax = 127 if np_ == 8 else 7
    dmax = np.float32(dx.max())
    sg = np.float32(dmax * np.float32(127) / np.float32(qmax))
    ratio = np.where(sg > 0, np.repeat(dx, 128) / sg, 0).astype(np.float32)
    q = np.rint((x8.astype(np.float32) * ratio).astype(np.float32)).astype(np.int64)
    q = np.clip(q, -qmax - 1, qmax)
    return q, float(sg), int(q.sum())


def planes_words(xq, np_):
    """xq [D] -> planes [D/32 * np] (word w, plane b at w * np + b)."""
    D = len(xq)
    u = (np.asarray(xq, np.int64) & 0xFF).reshape(D // 32, 32)
    out = np.zeros((D // 32, np_), np.uint64)
    for b in range(np_):
        out[:, b] = (((u >> b) & 1).astype(np.uint64) << np.arange(32, dtype=np.uint64)).sum(axis=1)
    return out.reshape(-1).astype(np.uint32)


# ---- t2s layout (SWAR) ------------------------------------------------------------------------------------------

def pack_t2s(trits, s):
    """Trits [M][K] and scales [M][K/128] -> (uint32 words [tile][block][4][64][4], uint32 scales [tile][block][64]).
    Tiles of 128 rows: lane l = rows A = l and B = 64 + l; word k of a lane (k < 16) = columns 8k..8k+7, column
    8k + i at bits 2i (A) and 16 + 2i (B), as t + 1. Run r of 64 uint4 holds words 4r..4r+3."""
    M, K = trits.shape
    nb, nt = K // 128, (M + 127) // 128
    t = np.zeros((nt * 128, K), np.uint32)
    t[:M] = trits.astype(np.int64) + 1
    t = t.reshape(nt, 2, 64, nb, 16, 8)                                    # tile, A/B, lane, block, word, column
    sh = (2 * np.arange(8)).astype(np.uint32)
    half = (t << sh).sum(axis=5, dtype=np.uint32)                           # [nt][2][64][nb][16]
    word = half[:, 0] | (half[:, 1] << np.uint32(16))                       # [nt][64][nb][16]
    word = word.transpose(0, 2, 3, 1).reshape(nt, nb, 4, 4, 64).transpose(0, 1, 2, 4, 3)   # [nt][nb][run][l][4]
    sp = np.zeros((nt * 128, nb), np.float16)
    sp[:M] = s
    bits = sp.view(np.uint16).astype(np.uint32).reshape(nt, 2, 64, nb)
    sc = (bits[:, 0] | (bits[:, 1] << np.uint32(16))).transpose(0, 2, 1)   # [nt][nb][64]
    return np.ascontiguousarray(word), np.ascontiguousarray(sc)


# ---- activations ----------------------------------------------------------------------------------------------------

def sign_bits(signs):
    """+-1 per column -> K / 32 uint32 words (bit set = -1)."""
    b = (np.asarray(signs) < 0).astype(np.uint64).reshape(-1, 32)
    return (b << np.arange(32, dtype=np.uint64)).sum(axis=1).astype(np.uint32)


def fwht_f32(v):
    """Walsh-Hadamard butterflies over the last axis (1024), h = 512 .. 1, in float32 (as had_q8; unnormalised)."""
    v = v.astype(np.float32)
    n = v.shape[-1]
    h = n // 2
    while h >= 1:
        x = v.reshape(*v.shape[:-1], n // (2 * h), 2, h)
        a, b = x[..., 0, :], x[..., 1, :]
        v = np.stack([a + b, a - b], axis=-2).reshape(v.shape)
        h //= 2
    return v


def had_q8_ref(x, signs, perm=None, mode=0, w=None, eps=1e-6):
    """x [K] float32 (mode 2: gate | up, [2K]) -> (x8 int8 [K], dx float32 [K/128], xs int32 [K/128], rotated
    float32 [K] before quantization). The float32 steps follow the kernel exactly, except mode 1's r and mode 2's
    silu (device exp / rsqrt): those are computed in float64 here."""
    K = len(signs)
    j = np.arange(K) if perm is None else np.asarray(perm)
    x = np.asarray(x, np.float32)
    if mode == 0:
        f = x[j]
    elif mode == 1:
        f = (x[j] * np.asarray(w, np.float32)[j]).astype(np.float32)
    else:
        g = x[j].astype(np.float64)
        f = (g / (1 + np.exp(-g)) * x[K + j]).astype(np.float32)
    v = np.where(np.asarray(signs) < 0, -f, f).astype(np.float32)
    v = fwht_f32(v.reshape(-1, 1024)).reshape(K)
    blk = v.reshape(-1, 128)
    m = np.abs(blk).max(axis=1).astype(np.float32)
    with np.errstate(divide="ignore"):
        inv = np.where(m > 0, np.float32(127) / m, np.float32(0)).astype(np.float32)
    q = np.rint(blk * inv[:, None]).astype(np.int32)
    r = 1.0
    if mode == 1:
        r = 1.0 / np.sqrt((x[:K].astype(np.float64) ** 2).mean() + eps)
    dx = (m.astype(np.float64) / 127 / 32 * r).astype(np.float32)
    return q.reshape(K).astype(np.int8), dx, q.sum(axis=1).astype(np.int32), v


def rotate_ref(x, signs, perm=None):
    """The exact rotation in float64: H (s * P x) per block of 1024, H normalised (orthonormal)."""
    j = np.arange(len(signs)) if perm is None else np.asarray(perm)
    v = (np.asarray(x, np.float64)[j] * np.asarray(signs)).reshape(-1, 1024)
    n = 1024
    h = n // 2
    while h >= 1:
        t = v.reshape(v.shape[0], n // (2 * h), 2, h)
        v = np.stack([t[:, :, 0] + t[:, :, 1], t[:, :, 0] - t[:, :, 1]], axis=2).reshape(v.shape)
        h //= 2
    return (v / 32.0).reshape(-1)


def pack_x8(x8):
    """int8 [..., K] -> uint32 [..., K / 4] (4 a word, column order)."""
    return np.ascontiguousarray(np.asarray(x8, np.int8)).view(np.uint32)


# ---- references -------------------------------------------------------------------------------------------------

def ref_int(trits, x8):
    """Exact integer products per (token, row, block of 128): trits [M][K], x8 [NT][K] -> int64 [NT][M][K/128]."""
    M, K = trits.shape
    t = trits.astype(np.int64).reshape(M, K // 128, 128)
    x = np.asarray(x8, np.int64).reshape(-1, K // 128, 128)
    return np.einsum("rbk,nbk->nrb", t, x)


def ref_y(I, s, dx):
    """Float64 result: sum over blocks of s[row][b] * dx[t][b] * I[t][row][b] -> [NT][M]."""
    return np.einsum("nrb,rb,nb->nr", I.astype(np.float64), np.asarray(s, np.float64), np.asarray(dx, np.float64))
