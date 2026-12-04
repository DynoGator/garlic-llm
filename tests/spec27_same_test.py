"""Several tokens a pass against one token a pass, on the synthetic model (tests/ref27_synthetic_test.py's), with the
engine's arithmetic in numpy: how often the reply is the same, and where it first differs.

One token a pass: each token is drawn with its seed from the model's state, and the Gated DeltaNet state is rounded to
int8 (a float per 32 values of a row, as shaders/q27.cl delta_step_q8) after every token.
Several a pass (chat/engine_spec27.inc): the token and up to K drafts as rows; a draft is kept when its row drew it
with the same seed; the state is rounded after every row, the drafts' too (shaders/q27.cl delta_rows_q8_v: S8_ROUND
between its rows; without it two drafts kept skipped one rounding and no reply of this test stayed the same), and
the commit runs the drafts kept again from the state stored after the token. So:
  - without noise the arithmetic is the same with any number of drafts: the reply must be identical (checked);
  - on the console the products of 2 and 3 rows round differently from those of 1 (measured in the emulator:
    relative differences up to 7e-6), which numpy cannot reproduce: `eps` stands for it, a relative noise on every
    matrix product of the passes with drafts. This model's logits are those of random weights, nearly flat, so it
    shows the noise far more than a trained model does: the figures are a ceiling, not what a chat sees.
Drafts come from an oracle that knows the one-token reply and is right with a given probability (what the head does
only matters through how many drafts a pass keeps).

Run: python tests/spec27_same_test.py [--tokens=120] [--runs=6]
"""
import copy
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pc"))
sys.path.insert(0, str(ROOT / "tests"))
import convert_27b as cv  # noqa: E402
import ref_27b  # noqa: E402
import ref27_synthetic_test as syn  # noqa: E402
from gguf_read import Gguf, open_source  # noqa: E402

arg = lambda k, d: next((a.split("=", 1)[1] for a in sys.argv if a.startswith(f"--{k}=")), d)
N_TOK, RUNS = int(arg("tokens", 120)), int(arg("runs", 6))


def q8(S):
    """The state as the engine stores it: per (row, 32 values) a scale max / 127 and signed bytes."""
    g = S.reshape(S.shape[0], S.shape[1], -1, 32)
    m = np.abs(g).max(axis=3, keepdims=True)
    inv = np.where(m > 0, np.float32(127) / np.where(m > 0, m, np.float32(1)), np.float32(0)).astype(np.float32)
    q = np.clip(np.rint(g * inv), -127, 127).astype(np.float32)
    return (q * (m * np.float32(1 / 127))).reshape(S.shape).astype(np.float32)


class Stepper:
    """ref_27b.forward one token at a time, with the state at hand: feed() gives the normed final state of the token."""

    def __init__(self, m):
        self.m = m
        self.W = {}
        H = m.hidden
        rb = H // 128 * cv.BLK
        rare = m.recs[m.head_idx + 3]
        rows = np.asarray(m.w[rare[0]:rare[0] + rare[2] * rb]).reshape(-1, cv.BLK)
        t, d = cv.ptq1_trits(rows)
        Wr = (t.astype(np.float32) * d.view(np.float16).astype(np.float32)[:, None]).reshape(-1, H)
        self.head = np.zeros((m.recs[0][2], H), np.float32)   # lm_head by token id, in the rotated basis
        self.head[m.ids[:m.head_res]] = m.dense(m.head_idx)[:m.head_res]
        self.head[m.ids[m.head_res:]] = Wr
        self.in_head = np.zeros(m.recs[0][2], bool)
        self.in_head[m.ids] = True
        self.eps, self.noise_key = 0.0, 0
        self.reset()

    def reset(self):
        m = self.m
        self.pos = 0
        self.S = {i: np.zeros((m.n_vh, m.dk, m.dv), np.float32) for i in range(m.n_layers) if not m.full(i)}
        cn = 2 * m.n_kh * m.dk + m.n_vh * m.dv
        self.conv = {i: np.zeros((3, cn), np.float32) for i in self.S}
        self.K = {i: [] for i in range(m.n_layers) if m.full(i)}
        self.V = {i: [] for i in self.K}

    def snapshot(self):
        return (self.pos, copy.deepcopy(self.S), copy.deepcopy(self.conv), {i: len(k) for i, k in self.K.items()})

    def restore(self, snap):
        self.pos, self.S, self.conv = snap[0], copy.deepcopy(snap[1]), copy.deepcopy(snap[2])
        for i, n in snap[3].items():
            del self.K[i][n:], self.V[i][n:]

    def round_state(self):
        for i in self.S:
            self.S[i] = q8(self.S[i])

    def mm(self, idx, x):
        m = self.m
        if idx not in self.W:
            self.W[idx] = m.dense(idx)
        fmt, C = m.recs[idx][5], m.recs[idx][3]
        if fmt in cv.TERNARY_FMTS:
            x = ref_27b.rotate((x * m.signs[C])[None, :], m.had_block)[0]
        y = self.W[idx] @ x
        if self.eps:   # (the same noise when the same token is fed again at the same place: the commit)
            r = np.random.default_rng((self.noise_key, self.pos, idx))
            y = y * (1 + self.eps * r.standard_normal(len(y)).astype(np.float32))
        return y.astype(np.float32)

    def logits(self, h):
        m = self.m
        x = ref_27b.rotate((h * m.signs[m.hidden])[None, :], m.had_block)[0]
        lg = self.head @ x
        if self.eps:
            r = np.random.default_rng((self.noise_key, self.pos, 9999))
            lg = lg * (1 + self.eps * r.standard_normal(len(lg)).astype(np.float32))
        return np.where(self.in_head, lg, -np.inf).astype(np.float32)

    def feed(self, tok):
        m, rms, silu = self.m, ref_27b.rmsnorm, ref_27b.silu
        x = m.embed([tok])[0].astype(np.float32)
        kd, vd, rep = m.n_kh * m.dk, m.n_vh * m.dv, m.n_vh // m.n_kh
        half = m.rope_dim // 2
        ang = self.pos * (m.theta ** (-2.0 * np.arange(half) / m.rope_dim))
        cos, sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
        nfull = 0
        for i in range(m.n_layers):
            b = m.base[i]
            xn = rms(x, m.f32(b), m.eps)
            if not m.full(i):
                lin = np.concatenate([self.mm(b + 2, xn), self.mm(b + 10, xn)])
                cn = 2 * kd + vd
                w = m.f32(b + 3).reshape(cn, 4)
                hist = self.conv[i]
                raw = lin[:cn].copy()
                y = w[:, 0] * hist[0] + w[:, 1] * hist[1] + w[:, 2] * hist[2] + w[:, 3] * raw
                self.conv[i] = np.stack([hist[1], hist[2], raw])
                lin[:cn] = silu(y)
                A, dt, gw = m.f32(b + 4), m.f32(b + 5), m.f32(b + 6)
                S = self.S[i]
                q = lin[:kd].reshape(m.n_kh, m.dk)
                k = lin[kd:2 * kd].reshape(m.n_kh, m.dk)
                v = lin[2 * kd:2 * kd + vd].reshape(m.n_vh, m.dv)
                zz = lin[2 * kd + vd:2 * kd + 2 * vd].reshape(m.n_vh, m.dv)
                bb = lin[2 * kd + 2 * vd:2 * kd + 2 * vd + m.n_vh]
                aa = lin[2 * kd + 2 * vd + m.n_vh:2 * kd + 2 * vd + 2 * m.n_vh]
                q = q / np.sqrt((q * q).sum(axis=1, keepdims=True) + 1e-6) / np.sqrt(m.dk)
                k = k / np.sqrt((k * k).sum(axis=1, keepdims=True) + 1e-6)
                out = np.empty(vd, np.float32)
                for h in range(m.n_vh):
                    kh = h // rep
                    beta = 1 / (1 + np.exp(-bb[h]))
                    sp = aa[h] + dt[h]
                    sp = sp if sp > 20 else np.log1p(np.exp(sp))
                    S[h] *= np.exp(A[h] * sp)
                    delta = (v[h] - S[h].T @ k[kh]) * beta
                    S[h] += np.outer(k[kh], delta)
                    o = S[h].T @ q[kh]
                    out[h * m.dv:(h + 1) * m.dv] = o / np.sqrt((o * o).mean() + m.eps) * gw * silu(zz[h])
                x = x + self.mm(b + 7, out)
                mlp = b + 8
            else:
                hd, nh, nkv = m.head_dim, m.n_heads, m.n_kv
                qkv = self.mm(b + 4, xn)
                q = rms(qkv[:nh * hd].reshape(nh, hd), m.f32(b + 2), m.eps)
                k = rms(qkv[nh * hd:(nh + nkv) * hd].reshape(nkv, hd), m.f32(b + 3), m.eps)
                v = qkv[(nh + nkv) * hd:(nh + 2 * nkv) * hd].reshape(nkv, hd)
                gate = qkv[(nh + 2 * nkv) * hd:].reshape(nh, hd)

                def rope(a):
                    a = a.copy()
                    x1, x2 = a[:, :half].copy(), a[:, half:2 * half].copy()
                    a[:, :half] = x1 * cos - x2 * sin
                    a[:, half:2 * half] = x2 * cos + x1 * sin
                    return a
                q, k = rope(q), rope(k)
                self.K[i].append(k), self.V[i].append(v)
                Ks, Vs = np.stack(self.K[i]), np.stack(self.V[i])
                if m.window and m.wmask >> nfull & 1:
                    Ks, Vs = Ks[-m.window:], Vs[-m.window:]
                nfull += 1
                att = np.empty((nh, hd), np.float32)
                g = nh // nkv
                for h in range(nh):
                    s = Ks[:, h // g] @ q[h] / np.sqrt(hd)
                    p = np.exp(s - s.max())
                    att[h] = (p / p.sum()) @ Vs[:, h // g]
                att = att * (1 / (1 + np.exp(-gate)))
                x = x + self.mm(b + 5, att.reshape(-1))
                mlp = b + 6
            xn = rms(x, m.f32(b + 1), m.eps)
            gu = self.mm(mlp, xn)
            x = x + self.mm(mlp + 1, silu(gu[:m.inter]) * gu[m.inter:])
        self.pos += 1
        return rms(x, m.f32(1), m.eps)


def draw(logits, temp, seed):
    """sample(): the largest logit, or with temperature Gumbel noise per row from the seed, among those within min-p."""
    if temp <= 0:
        return int(np.argmax(logits))
    inv = 1.0 / temp
    u = np.random.default_rng(seed).random(len(logits))
    score = np.where(logits >= logits.max() - 2.9957 / inv, logits * inv - np.log(-np.log(u)), -np.inf)
    return int(np.argmax(score))


def one_a_pass(st, prompt, n, temp, seed0):
    st.reset()
    st.eps = 0.0
    for t in prompt:
        h = st.feed(t)
        st.round_state()
    out = []
    for k in range(n):
        t = draw(st.logits(h), temp, seed0 + k)
        out.append(t)
        h = st.feed(t)
        st.round_state()
    return out


def several_a_pass(st, prompt, n, temp, seed0, base, right, kmax, eps, rng):
    """The reply with up to kmax drafts a pass; the oracle drafts base's tokens, each right with probability `right`.
    Gives the tokens and how many passes of 1, 2, 3 rows there were."""
    st.reset()
    st.eps = 0.0
    for t in prompt:
        h = st.feed(t)
        st.round_state()
    tok = draw(st.logits(h), temp, seed0)
    out, passes = [tok], [0, 0, 0]
    vocab = np.flatnonzero(st.in_head)
    while len(out) < n:
        k = len(out) - 1                     # tok is the reply's token k; its row draws token k + 1 with seed0 + k + 1
        K = min(kmax, n - len(out) - 1)
        d = [base[k + 1 + i] if k + 1 + i < len(base) and rng.random() < right else int(rng.choice(vocab))
             for i in range(K)]
        st.eps, st.noise_key = (eps if K else 0.0), 1
        h0 = st.feed(tok)
        st.round_state()
        snap = st.snapshot()
        r = [draw(st.logits(h0), temp, seed0 + k + 1)]
        for i in range(K):
            st_h = st.feed(d[i])
            st.round_state()
            r.append(draw(st.logits(st_h), temp, seed0 + k + 2 + i))
        j = 0
        while j < K and r[j] == d[j]:
            j += 1
        st.restore(snap)
        for i in range(j):
            st.feed(d[i])
            st.round_state()
        passes[K] += 1
        out += d[:j] + [r[j]]
        tok = r[j]
    return out[:n], passes


def main():
    rng = np.random.default_rng(11)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        td = Path(td)
        syn.write_gguf(td / "tiny.gguf")
        np.save(td / "keep.npy", syn.rng.permutation(syn.VOCAB)[:syn.VOCAB - 12])
        g = Gguf(open_source(td / "tiny.gguf"), {cv.PTQ1_0: (128, cv.BLK)})
        s = cv.Shape(g)
        opt = dict(head=448, groups=0, calib=None, safety=1.0, ab8=False, state32=False, drop=set(), layout="t1",
                   keep=str(td / "keep.npy"))
        cv.convert(g, s, opt, td / "out", td / "out")
        m = ref_27b.Model27(td / "out" / "model.idx", td / "out" / cv.WEIGHTS_NAME)
        st = Stepper(m)
        fails = 0
        cases = [("no drafts", 0, 0.0, 0.0), ("1 draft a pass, 0.6 right", 1, 0.6, 0.0),
                 ("2 drafts a pass, 0.9 right", 2, 0.9, 0.0),
                 ("1 draft, 0.6 right, eps 3e-6", 1, 0.6, 3e-6), ("2 drafts, 0.9 right, eps 3e-6", 2, 0.9, 3e-6),
                 ("2 drafts, 0.9 right, eps 3e-5", 2, 0.9, 3e-5)]
        print(f"{RUNS} prompts x greedy and T 0.7, replies of {N_TOK} tokens; the same reply as one token a pass?")
        for name, kmax, right, eps in cases:
            same = total = 0
            first, toks_same, toks_all, rows = [], 0, 0, [0, 0, 0]
            for run in range(RUNS):
                prompt = [int(t) for t in np.random.default_rng(100 + run).choice(np.flatnonzero(st.in_head), 12)]
                for temp in (0.0, 0.7):
                    base = one_a_pass(st, prompt, N_TOK, temp, 1000 * run)
                    got, ps = several_a_pass(st, prompt, N_TOK, temp, 1000 * run, base, right, kmax, eps, rng)
                    rows = [a + b for a, b in zip(rows, ps)]
                    total += 1
                    diff = next((i for i in range(N_TOK) if got[i] != base[i]), None)
                    same += diff is None
                    toks_same += N_TOK if diff is None else diff
                    toks_all += N_TOK
                    if diff is not None:
                        first.append(diff)
            print(f"  {name}: {same} of {total} replies identical; tokens before the first difference {toks_same} of "
                  f"{toks_all} ({100 * toks_same / toks_all:.1f} %); passes of 1 / 2 / 3 rows {rows}"
                  + (f"; first differences at {sorted(first)}" if first else ""), flush=True)
            if eps == 0.0 and same != total:   # (the same arithmetic: it must be the same reply)
                fails += 1
                print("  FAIL: without noise the reply must be identical, whatever the drafts")
        m.w._mmap.close()
        g.src.f.close()
    print("spec27 same test:", "ok" if not fails else f"{fails} failed")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
