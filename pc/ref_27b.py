"""The 27B mode's arithmetic in numpy, on the converted file (model.idx + weights file of pc/convert_27b.py): what
chat/engine.c (step / prefill) and shaders/q27.cl compute, in fp32, without the GPU. For checking the converter and
the engine's math against another implementation of the model (tests/ref27_synthetic_test.py on a small random model;
in the cloud, the logits of the real model's runtime on the same prompt), and later the console's logits.

  python ref_27b.py --idx=chat/assets_27b/model.idx --weights=models/bonsai-2.5-27b-t1.bin --tokens=1,2,3 [--whole]
      -> the top 10 tokens after the prompt, and the logits of every position in ref_logits.npy (--out=FILE)
      --whole: the whole model of a file with an extension (convert_27b.py --ext): the left-out layers in their
      places and lm_head whole, as the engine runs it with a second block of GPU memory (chat/engine_view.inc)

Slow on purpose (every matrix is decoded once per call, ~24 G weights): a few minutes per prompt on a big machine.
"""

import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from convert_27b import (BLK, F_F16, F_I8, F_T1, LAYOUT_OF_FMT, LAYOUTS, TERNARY_FMTS, TILE, pack_ranges,  # noqa: E402
                         ptq1_trits, rotate, t1_rows)


class Model27:
    def __init__(self, idx_path, weights_path, whole=False):
        d = Path(idx_path).read_bytes()
        (self.magic, self.n_layers, self.hidden, self.inter, self.n_heads, self.n_kv, self.head_dim, self.vocab,
         _, self.eos, _) = struct.unpack_from("<4s10I", d)
        assert self.magic == b"PMT5"
        self.eps, self.theta = struct.unpack_from("<2f", d, 44)
        self.gpu_size, n_t = struct.unpack_from("<QI", d, 180)
        x = struct.unpack_from("<16I", d, 192)
        self.n_kh, self.n_vh, self.dk, self.dv, self.rope_dim = x[:5]
        self.mask = x[5] | x[6] << 32
        self.flags, self.had_block, self.head_res, self.n_groups, self.gdn_n = x[8:13]
        self.window, self.wmask = x[14], x[15]   # (sliding window: positions, full-attention layers that take it)
        self.recs = [struct.unpack_from("<QQIIQI", d, 256 + 36 * i) for i in range(n_t)]
        self.w = np.memmap(weights_path, np.uint8, "r")
        self.override = {}   # record -> bytes that stand for it (a pack swapped into lm_head's slot)
        self.base = [0] * self.n_layers
        b = 2
        for i in range(self.n_layers):
            self.base[i] = b
            b += 8 if self.full(i) else self.gdn_n
        self.head_idx = b
        sg = self.recs[b + 1]
        widths = [(sg[4] >> (16 * k)) & 0xFFFF for k in range(sg[2])]
        allsg = self.f32(b + 1)
        self.signs, o = {}, 0
        for w in widths:
            self.signs[w] = allsg[o:o + w]
            o += w
        self.ids = np.frombuffer(self.raw(n_t - 1), np.uint32).copy()   # (the last record)
        self.packs = bool(self.flags & 32)
        if self.packs:   # lm_head's slot: the chat pack is in it; set_pack swaps in the code pack as the engine does
            self.pack_rec = {"chat": b + 5, "code": b + 6}
            self.pack_r0, self.pack_rows = self.recs[b + 5][4], self.recs[b + 5][2]
            self.slot_ids = {"chat": self.ids[self.pack_r0:self.pack_r0 + self.pack_rows].copy(),
                             "code": np.frombuffer(self.raw(b + 7), np.uint32).copy()}
        self.whole = False
        if whole:   # the extension (flag 64): its records after the core's, the left-out layers put back in their places
            assert self.flags & 64, "this model.idx has no extension (convert_27b.py --ext)"
            o = 256 + 36 * n_t
            magic, n_e, n_add, self.whole_rows, *rest = struct.unpack_from("<4s3I4IQQ", d, o)
            assert magic == b"PEXT"
            added = list(rest[:n_add])
            first = len(self.recs)
            self.recs += [struct.unpack_from("<QQIIQI", d, o + 48 + 36 * k) for k in range(n_e)]
            core_base, core_full, n_all = self.base, [self.full(i) for i in range(self.n_layers)], self.n_layers + n_add
            base, mask, c, eb = [], 0, 0, first
            for j in range(n_all):
                if j in added:   # (only Gated DeltaNet layers are left out)
                    base.append(eb)
                    eb += self.gdn_n
                else:
                    base.append(core_base[c])
                    mask |= core_full[c] << j
                    c += 1
            self.base, self.mask, self.n_layers, self.head_whole, self.whole = base, mask, n_all, eb, True
        self.mtp0 = None
        if self.flags & 128:   # the MTP head's records (after the extension's table): head_forward, head_chain
            o = 256 + 36 * n_t
            o += 48 + 36 * struct.unpack_from("<I", d, o + 4)[0]
            magic, n_m, _, _ = struct.unpack_from("<4sIQQ", d, o)
            assert magic == b"PMTP"
            self.mtp0 = len(self.recs)
            self.recs += [struct.unpack_from("<QQIIQI", d, o + 24 + 36 * k) for k in range(n_m)]

    def full(self, i):
        return self.mask >> i & 1

    def raw(self, i):
        if i in self.override:
            return self.override[i]
        off, size = self.recs[i][0], self.recs[i][1]
        return bytes(self.w[off:off + size])

    def set_pack(self, which):
        """lm_head with the chat or the code pack in its slot (engine_lm_pack): the pack's codes, 4-bit scales and row
        floats where those rows are, and the slot's ids."""
        b = self.head_idx
        data = bytearray(self.raw(b) if b not in self.override else self.override[b])
        pk = self.raw(self.pack_rec[which])
        lay = LAYOUTS[LAYOUT_OF_FMT[self.recs[b][5]]]()
        o = 0
        for a, n in pack_ranges(lay.size, self.recs[b][2], self.pack_r0, self.hidden):
            data[a:a + n] = pk[o:o + n]
            o += n
        self.override[b] = bytes(data)
        self.ids[self.pack_r0:self.pack_r0 + self.pack_rows] = self.slot_ids[which]

    def f32(self, i):
        return np.frombuffer(self.raw(i), np.float32)

    def dense(self, i, rows=None):
        """A ternary matrix (t1 layout), or a small fp16 / int8 one, as float32 [rows][cols]."""
        off, size, R, C, sc, fmt = self.recs[i]
        if fmt == F_F16:
            return np.frombuffer(self.raw(i), np.float16).reshape(R, C).astype(np.float32)
        if fmt == F_I8:
            b = self.raw(i)
            q = np.frombuffer(b[:R * C], np.int8).reshape(R, C).astype(np.float32)
            return q * np.frombuffer(b[R * C:], np.float32)[:, None]
        if fmt != F_T1:   # (kernels-27b's layouts: their own unpacker)
            t, d = LAYOUTS[LAYOUT_OF_FMT[fmt]]().weights(self.raw(i), R, C)
            return t.astype(np.float32) * np.repeat(d, 128, axis=1)
        assert fmt == F_T1
        blocks = t1_rows(self.raw(i), C)[:R if rows is None else rows]
        t, dbits = ptq1_trits(blocks.reshape(-1, BLK))
        d = dbits.view(np.float16).astype(np.float32)
        return (t.astype(np.float32) * d[:, None]).reshape(-1, C)

    def mm(self, i, X):
        """X (T, cols) -> X @ W^T, X rotated first (D, then H in blocks) for a ternary matrix."""
        fmt, C = self.recs[i][5], self.recs[i][3]
        if fmt in TERNARY_FMTS:
            X = rotate(X * self.signs[C][None, :], self.had_block)
        return X @ self.dense(i).T

    def embed(self, tokens):
        """Embedding rows from the disk part, rotated back: h = D (H z)."""
        off, size, R, C, _, _ = self.recs[0]
        rb = C // 128 * BLK
        rows = np.stack([np.asarray(self.w[off + t * rb:off + (t + 1) * rb]) for t in tokens])
        t, dbits = ptq1_trits(rows.reshape(-1, BLK))
        z = (t.astype(np.float32) * dbits.view(np.float16).astype(np.float32)[:, None]).reshape(len(tokens), C)
        return rotate(z, self.had_block) * self.signs[C][None, :]

    def lm_head_all(self, xn):
        """Logits of every token id: the resident rows and probes from the GPU part, the rare rows from the disk (the
        whole model: lm_head whole, in the ids record's order)."""
        if self.whole:
            logits = np.full((len(xn), self.recs[0][2]), -np.inf, np.float32)
            logits[:, self.ids[:self.whole_rows]] = self.mm(self.head_whole, xn)[:, :self.whole_rows]
            return logits
        res = self.mm(self.head_idx, xn)[:, :self.head_res]
        rare_rec = self.recs[self.head_idx + 3]
        H = self.hidden
        rb = H // 128 * BLK
        rows = np.asarray(self.w[rare_rec[0]:rare_rec[0] + rare_rec[2] * rb]).reshape(-1, BLK)
        t, dbits = ptq1_trits(rows)
        Wr = (t.astype(np.float32) * dbits.view(np.float16).astype(np.float32)[:, None]).reshape(-1, H)
        xr = rotate(xn * self.signs[H][None, :], self.had_block)
        logits = np.full((len(xn), self.recs[0][2]), -np.inf, np.float32)   # (every token id; not in lm_head: -inf)
        logits[:, self.ids[:self.head_res]] = res
        logits[:, self.ids[self.head_res:]] = xr @ Wr.T
        return logits


def rmsnorm(x, w, eps):
    return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps) * w


def silu(x):
    return x / (1.0 + np.exp(-x))


# ---- the MTP head (pc/convert_27b.py --mtp, chat/engine_spec27.inc) -------------------------------------------------
# Records from m.mtp0: pre_e, pre_h, fc_e, fc_h, attn_norm, mlp_norm, q_norm, k_norm, wqkv, wo, wgu, wdown, norm.
# Index i of the head's sequence takes (h_i, x_{i+1}): the model's state after its final norm and the next token's
# embedding; its output (after `norm`) goes to lm_head for the draft of x_{i+2}, and is the h of a chained step.

def _head_rope(m, a, pos):
    half = m.rope_dim // 2
    ang = np.asarray(pos, np.float64)[:, None] * (m.theta ** (-2.0 * np.arange(half) / m.rope_dim))[None, :]
    cos, sin = np.cos(ang).astype(np.float32)[:, None, :], np.sin(ang).astype(np.float32)[:, None, :]
    a = a.copy()
    x1, x2 = a[..., :half].copy(), a[..., half:2 * half].copy()
    a[..., :half] = x1 * cos - x2 * sin
    a[..., half:2 * half] = x2 * cos + x1 * sin
    return a


def _head_in(m, emb, h, pos):
    """x = fc([norm_e(emb), norm_h(h)]), then the layer's q, k (normed, with RoPE at pos), v and gate."""
    b, hd, nh, nkv = m.mtp0, m.head_dim, m.n_heads, m.n_kv
    x = m.mm(b + 2, rmsnorm(emb, m.f32(b), m.eps)) + m.mm(b + 3, rmsnorm(h, m.f32(b + 1), m.eps))
    qkv = m.mm(b + 8, rmsnorm(x, m.f32(b + 4), m.eps))
    T = len(x)
    q = rmsnorm(qkv[:, :nh * hd].reshape(T, nh, hd), m.f32(b + 6), m.eps)
    k = rmsnorm(qkv[:, nh * hd:(nh + nkv) * hd].reshape(T, nkv, hd), m.f32(b + 7), m.eps)
    v = qkv[:, (nh + nkv) * hd:(nh + 2 * nkv) * hd].reshape(T, nkv, hd)
    gate = qkv[:, (nh + 2 * nkv) * hd:].reshape(T, nh, hd)
    return x, _head_rope(m, q, pos), _head_rope(m, k, pos), v, gate


def _head_out(m, x, att, gate):
    b = m.mtp0
    att = att * (1 / (1 + np.exp(-gate)))
    x = x + m.mm(b + 9, att.reshape(len(x), -1))
    gu = m.mm(b + 10, rmsnorm(x, m.f32(b + 5), m.eps))
    x = x + m.mm(b + 11, silu(gu[:, :m.inter]) * gu[:, m.inter:])
    return rmsnorm(x, m.f32(b + 12), m.eps)


def _head_attend(m, q, K, V):
    """One query row [n_heads][hd] over keys K, values V [P][n_kv][hd]."""
    g = m.n_heads // m.n_kv
    out = np.empty_like(q)
    for hh in range(m.n_heads):
        s = K[:, hh // g] @ q[hh] / np.sqrt(m.head_dim)
        p = np.exp(s - s.max())
        out[hh] = (p / p.sum()) @ V[:, hh // g]
    return out


def head_forward(m, emb, h):
    """The head over the pairs (h[i], emb[i]) of a text, i = 0..T-1 (emb[i]: the embedding of token i + 1), each
    seeing the pairs up to its own. Gives its outputs [T][hidden] and the layer's keys and values (for head_chain)."""
    T = len(h)
    x, q, k, v, gate = _head_in(m, emb, h, np.arange(T))
    att = np.stack([_head_attend(m, q[i], k[:i + 1], v[:i + 1]) for i in range(T)])
    return _head_out(m, x, att, gate), k, v


def head_chain(m, emb2, h2, k, v):
    """The chained second step: row i is the pair (h2[i], emb2[i]) at head index i + 1 (h2[i]: the head's own output
    at i; emb2[i]: the embedding of the token drafted there), seeing the text's pairs 0..i and itself."""
    T = len(h2)
    x, q, k2, v2, gate = _head_in(m, emb2, h2, np.arange(T) + 1)
    att = np.stack([_head_attend(m, q[i], np.concatenate([k[:i + 1], k2[i:i + 1]]), np.concatenate([v[:i + 1], v2[i:i + 1]]))
                    for i in range(T)])
    return _head_out(m, x, att, gate)


def forward(m, tokens):
    """Logits (T, vocab) of every position of a prompt, starting from an empty conversation."""
    T, H = len(tokens), m.hidden
    x = m.embed(tokens).astype(np.float32)
    kd, vd = m.n_kh * m.dk, m.n_vh * m.dv
    rep = m.n_vh // m.n_kh
    half = m.rope_dim // 2
    inv = m.theta ** (-2.0 * np.arange(half) / m.rope_dim)
    ang = np.arange(T)[:, None] * inv[None, :]
    cos, sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    nfull = 0
    for i in range(m.n_layers):
        b = m.base[i]
        xn = rmsnorm(x, m.f32(b), m.eps)
        if not m.full(i):
            lin = np.concatenate([m.mm(b + 2, xn), m.mm(b + 10, xn)], axis=1)
            conv_n = 2 * kd + vd
            w = m.f32(b + 3).reshape(conv_n, 4)
            pad = np.concatenate([np.zeros((3, conv_n), np.float32), lin[:, :conv_n]])
            y = sum(w[:, j][None, :] * pad[j:j + T] for j in range(4))
            lin[:, :conv_n] = silu(y)
            A, dt, gw = m.f32(b + 4), m.f32(b + 5), m.f32(b + 6)
            S = np.zeros((m.n_vh, m.dk, m.dv), np.float32)
            out = np.empty((T, vd), np.float32)
            for t in range(T):
                q = lin[t, :kd].reshape(m.n_kh, m.dk)
                k = lin[t, kd:2 * kd].reshape(m.n_kh, m.dk)
                v = lin[t, 2 * kd:2 * kd + vd].reshape(m.n_vh, m.dv)
                z = lin[t, 2 * kd + vd:2 * kd + 2 * vd].reshape(m.n_vh, m.dv)
                bb = lin[t, 2 * kd + 2 * vd:2 * kd + 2 * vd + m.n_vh]
                aa = lin[t, 2 * kd + 2 * vd + m.n_vh:2 * kd + 2 * vd + 2 * m.n_vh]
                q = q / np.sqrt((q * q).sum(axis=1, keepdims=True) + 1e-6) / np.sqrt(m.dk)
                k = k / np.sqrt((k * k).sum(axis=1, keepdims=True) + 1e-6)
                for h in range(m.n_vh):
                    kh = h // rep
                    beta = 1 / (1 + np.exp(-bb[h]))
                    sp = aa[h] + dt[h]
                    sp = sp if sp > 20 else np.log1p(np.exp(sp))
                    S[h] *= np.exp(A[h] * sp)
                    delta = (v[h] - S[h].T @ k[kh]) * beta
                    S[h] += np.outer(k[kh], delta)
                    o = S[h].T @ q[kh]
                    o = o / np.sqrt((o * o).mean() + m.eps) * gw * silu(z[h])
                    out[t, h * m.dv:(h + 1) * m.dv] = o
            x = x + m.mm(b + 7, out)
            mlp = b + 8
        else:
            hd, nh, nkv = m.head_dim, m.n_heads, m.n_kv
            qkv = m.mm(b + 4, xn)
            q = qkv[:, :nh * hd].reshape(T, nh, hd)
            k = qkv[:, nh * hd:(nh + nkv) * hd].reshape(T, nkv, hd)
            v = qkv[:, (nh + nkv) * hd:(nh + 2 * nkv) * hd].reshape(T, nkv, hd)
            gate = qkv[:, (nh + 2 * nkv) * hd:].reshape(T, nh, hd)
            q = rmsnorm(q, m.f32(b + 2), m.eps)
            k = rmsnorm(k, m.f32(b + 3), m.eps)

            def rope(a):
                a = a.copy()
                x1, x2 = a[..., :half].copy(), a[..., half:2 * half].copy()
                a[..., :half] = x1 * cos[:, None, :] - x2 * sin[:, None, :]
                a[..., half:2 * half] = x2 * cos[:, None, :] + x1 * sin[:, None, :]
                return a
            q, k = rope(q), rope(k)
            att = np.empty((T, nh, hd), np.float32)
            g = nh // nkv
            seen = np.tril(np.ones((T, T), bool))
            if m.window and m.wmask >> nfull & 1:   # (only the last `window` positions: q - window < p <= q)
                seen &= np.arange(T)[None, :] > np.arange(T)[:, None] - m.window
            nfull += 1
            for h in range(nh):
                s = q[:, h] @ k[:, h // g].T / np.sqrt(hd)
                s = np.where(seen, s, -np.inf)
                p = np.exp(s - s.max(axis=1, keepdims=True))
                att[:, h] = (p / p.sum(axis=1, keepdims=True)) @ v[:, h // g]
            att = att * (1 / (1 + np.exp(-gate)))
            x = x + m.mm(b + 5, att.reshape(T, nh * hd))
            mlp = b + 6
        xn = rmsnorm(x, m.f32(b + 1), m.eps)
        gu = m.mm(mlp, xn)
        x = x + m.mm(mlp + 1, silu(gu[:, :m.inter]) * gu[:, m.inter:])
    return m.lm_head_all(rmsnorm(x, m.f32(1), m.eps))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    arg = lambda k, d=None: next((a.split("=", 1)[1] for a in sys.argv if a.startswith(f"--{k}=")), d)
    m = Model27(arg("idx"), arg("weights"), whole="--whole" in sys.argv)
    tokens = [int(t) for t in arg("tokens").split(",")]
    logits = forward(m, tokens)
    np.save(arg("out", "ref_logits.npy"), logits)
    top = np.argsort(-logits[-1])[:10]
    print("top 10 after the prompt:", ", ".join(f"{t} ({logits[-1, t]:.3f})" for t in top))


if __name__ == "__main__":
    main()
