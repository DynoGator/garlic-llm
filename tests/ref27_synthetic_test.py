"""The 27B's converter and arithmetic end to end, on a small random model with the real one's structure (4 layers:
3 Gated DeltaNet + 1 full attention, GQA 6, 3 value heads per key head, ternary weights in a rotated basis).

1. Draws the model in the original checkpoint's terms: q_proj with query and gate interleaved per head, value heads
   grouped by key head, plain (unrotated) matrices that are exactly ternary once rotated.
2. Writes it as the GGUF the 27B comes in: value heads tiled, the rotation folded into the matrices (W_f = W D H),
   alpha / beta in f32, the embedding stored rotated, norms with their + 1.
3. Converts it with pc/convert_27b.py (and runs its --verify check on it), then computes the logits of a prompt with
   pc/ref_27b.py (the engine's arithmetic on the converted file) and with a plain implementation of the original
   model below; they must agree.

No network. Run (from the repository's root): python tests/ref27_synthetic_test.py
"""
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pc"))
import convert_27b as cv  # noqa: E402
import ref_27b  # noqa: E402
from gguf_read import Gguf, open_source  # noqa: E402

rng = np.random.default_rng(7)
H, INTER, NH, NKV, HD, ROPE, THETA, EPS = 1024, 2048, 12, 2, 256, 64, 1.0e7, 1e-6
NKH, NVH, DK, DV, CONVK, LAYERS, VOCAB, BLOCK = 8, 24, 128, 128, 4, 4, 512, 1024
KD, VD, REP = NKH * DK, NVH * DV, NVH // NKH
WIDTHS = [H, VD, INTER]
SIGNS = {w: rng.choice([-1.0, 1.0], w).astype(np.float32) for w in WIDTHS}


def hadamard(n):
    i = np.arange(n)
    return np.where(np.vectorize(lambda v: bin(v).count("1") & 1)(i[:, None] & i[None, :]), -1.0, 1.0) / np.sqrt(n)


HB = hadamard(BLOCK).astype(np.float64)


_BD = {}


def blockdiag_H(w):
    if w in _BD:
        return _BD[w]
    out = _BD[w] = np.zeros((w, w))
    for b in range(0, w, BLOCK):
        out[b:b + BLOCK, b:b + BLOCK] = HB
    return out


def ternary(rows, cols):
    """A folded matrix: trits and one fp16 scale per 128; its GGUF bytes and its float values."""
    t = rng.choice([-1, 0, 1], (rows * cols // 128, 128), p=[0.35, 0.3, 0.35]).astype(np.int8)
    d = (rng.uniform(0.01, 0.05, rows * cols // 128)).astype(np.float16)
    blocks = cv.ptq1_encode(t, d.view(np.uint16))
    vals = (t.astype(np.float64) * d.astype(np.float64)[:, None]).reshape(rows, cols)
    return blocks.reshape(rows, -1), vals


def unfold(vals):
    """The plain matrix W of a folded one: W_f = W D H, so W = W_f H D."""
    w = vals.shape[1]
    return (vals @ blockdiag_H(w)) * SIGNS[w][None, :]


def tiled_rows(n_heads_rows, head_dim):
    """For each grouped (original) row, the GGUF's (tiled) row: cv.gdn_v written once more, by hand."""
    out = np.empty(NVH * head_dim, np.int64)
    for g in range(NVH):
        k, v = divmod(g, REP)
        t = v * NKH + k
        out[g * head_dim:(g + 1) * head_dim] = np.arange(t * head_dim, (t + 1) * head_dim)
    return out


# ---- the model, in the checkpoint's terms (hf) and the GGUF's (gg) --------------------------------------------------
hf, gg = {}, {}   # gg: name -> (ggml type, dims (ggml order), bytes)


def put_t(name, blocks, rows, cols):
    gg[name] = (cv.PTQ1_0, (cols, rows), blocks.tobytes())


def put_f(name, arr, dims):
    gg[name] = (0, dims, np.ascontiguousarray(arr, np.float32).tobytes())


emb_blocks, emb_z = ternary(VOCAB, H)
put_t("token_embd.weight", emb_blocks, VOCAB, H)
hf["embed"] = (emb_z @ blockdiag_H(H)) * SIGNS[H][None, :]          # h = D (H z)
out_blocks, out_vals = ternary(VOCAB, H)
put_t("output.weight", out_blocks, VOCAB, H)
hf["lm_head"] = unfold(out_vals)
fn = rng.uniform(0.8, 1.2, H).astype(np.float32)
put_f("output_norm.weight", fn, (H,))
hf["norm"] = fn
tv = tiled_rows(NVH, DV)
th = tiled_rows(NVH, 1)
for i in range(LAYERS):
    P, L = f"blk.{i}.", {}
    for nm in ("attn_norm", "post_attention_norm"):
        v = rng.uniform(0.8, 1.2, H).astype(np.float32)
        put_f(P + nm + ".weight", v, (H,))
        L[nm] = v
    if i % 4 == 3:
        for nm, rows, cols in (("attn_q", 2 * NH * HD, H), ("attn_k", NKV * HD, H), ("attn_v", NKV * HD, H),
                               ("attn_output", H, NH * HD)):
            b, v = ternary(rows, cols)
            put_t(P + nm + ".weight", b, rows, cols)
            L[nm] = unfold(v)
        for nm in ("attn_q_norm", "attn_k_norm"):
            v = rng.uniform(0.8, 1.2, HD).astype(np.float32)
            put_f(P + nm + ".weight", v, (HD,))
            L[nm] = v
    else:
        b, v = ternary(2 * KD + VD, H)                       # q | k | v, v rows tiled in the GGUF
        put_t(P + "attn_qkv.weight", b, 2 * KD + VD, H)
        w = unfold(v)
        L["in_qkv"] = np.concatenate([w[:2 * KD], w[2 * KD:][tv]])
        b, v = ternary(VD, H)
        put_t(P + "attn_gate.weight", b, VD, H)
        L["in_z"] = unfold(v)[tv]
        b, v = ternary(H, VD)                                # folded with its columns grouped
        put_t(P + "ssm_out.weight", b, H, VD)
        L["out"] = unfold(v)
        for nm, key in (("ssm_beta", "in_b"), ("ssm_alpha", "in_a")):
            m = rng.normal(0, 0.02, (NVH, H)).astype(np.float16).astype(np.float32)   # (exact in fp16)
            L[key] = m
            put_f(P + nm + ".weight", m[np.argsort(th)], (H, NVH))   # GGUF row t = grouped row th^-1 ...
        A_log = rng.uniform(-1, 1, NVH).astype(np.float32)
        dt = rng.uniform(-2, 2, NVH).astype(np.float32)
        L["A"], L["dt"] = -np.exp(A_log), dt
        put_f(P + "ssm_a", (-np.exp(A_log))[np.argsort(th)], (NVH,))
        put_f(P + "ssm_dt.bias", dt[np.argsort(th)], (NVH,))
        conv = rng.normal(0, 0.3, (2 * KD + VD, CONVK)).astype(np.float32)
        L["conv"] = conv
        g_conv = np.concatenate([conv[:2 * KD], conv[2 * KD:][np.argsort(tv)]])
        put_f(P + "ssm_conv1d.weight", g_conv, (CONVK, 2 * KD + VD))
        gw = rng.uniform(0.8, 1.2, DV).astype(np.float32)
        put_f(P + "ssm_norm.weight", gw, (DV,))
        L["gnorm"] = gw
    for nm, rows, cols in (("ffn_gate", INTER, H), ("ffn_up", INTER, H), ("ffn_down", H, INTER)):
        b, v = ternary(rows, cols)
        put_t(P + nm + ".weight", b, rows, cols)
        L[nm] = unfold(v)
    hf[i] = L


def write_gguf(path):
    kv = []

    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    A = "qwen35."
    meta = [("general.architecture", 8, "qwen35"), (A + "block_count", 4, LAYERS), (A + "embedding_length", 4, H),
            (A + "feed_forward_length", 4, INTER), (A + "attention.head_count", 4, NH),
            (A + "attention.head_count_kv", 4, NKV), (A + "attention.key_length", 4, HD),
            (A + "rope.dimension_count", 4, ROPE), (A + "rope.freq_base", 6, THETA),
            (A + "attention.layer_norm_rms_epsilon", 6, EPS), (A + "ssm.group_count", 4, NKH),
            (A + "ssm.time_step_rank", 4, NVH), (A + "ssm.state_size", 4, DK), (A + "ssm.inner_size", 4, VD),
            (A + "ssm.conv_kernel", 4, CONVK), (A + "full_attention_interval", 4, 4),
            ("prism.hadamard.block_size", 4, BLOCK),
            ("prism.hadamard.transform", 8, "normalized-sylvester-walsh-hadamard"),
            ("prism.hadamard.axis", 8, "input-last-dimension"), ("prism.hadamard.sign_mode", 8, "explicit"),
            ("prism.hadamard.gdn_v_grouped", 7, True)]
    for k, t, v in meta:
        kv.append(s(k) + struct.pack("<I", t) + (s(v) if t == 8 else struct.pack({4: "<I", 6: "<f", 7: "<?"}[t], v)))
    kv.append(s("prism.hadamard.sign_widths") + struct.pack("<IIQ", 9, 5, 3) + struct.pack("<3i", *WIDTHS))
    sv = np.concatenate([SIGNS[w] for w in WIDTHS]).astype(np.int32)
    kv.append(s("prism.hadamard.sign_values") + struct.pack("<IIQ", 9, 5, len(sv)) + sv.tobytes())
    kv.append(s("prism.hadamard.inverse_weight_names") + struct.pack("<IIQ", 9, 8, 1) + s("token_embd.weight"))
    infos, data, off = [], b"", 0
    for name, (typ, dims, blob) in gg.items():
        infos.append(s(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims) +
                     struct.pack("<IQ", typ, off))
        pad = (-len(blob)) % 32
        data += blob + bytes(pad)
        off += len(blob) + pad
    head = b"GGUF" + struct.pack("<IQQ", 3, len(infos), len(kv)) + b"".join(kv) + b"".join(infos)
    head += bytes((-len(head)) % 32)
    path.write_bytes(head + data)


# ---- the original model, plainly -------------------------------------------------------------------------------------
def hf_forward(tokens, hidden=False, window=0):
    T = len(tokens)
    rms = lambda x, w: x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * w
    silu = lambda x: x / (1 + np.exp(-x))
    x = hf["embed"][tokens]
    half = ROPE // 2
    inv = THETA ** (-np.arange(0, ROPE, 2) / ROPE)
    ang = np.arange(T)[:, None] * inv[None, :]
    cos, sin = np.cos(ang), np.sin(ang)
    for i in range(LAYERS):
        L = hf[i]
        h = rms(x, L["attn_norm"])
        if i % 4 == 3:
            qg = (h @ L["attn_q"].T).reshape(T, NH, 2 * HD)
            q, gate = qg[..., :HD], qg[..., HD:]
            k = (h @ L["attn_k"].T).reshape(T, NKV, HD)
            v = (h @ L["attn_v"].T).reshape(T, NKV, HD)
            q, k = rms(q, L["attn_q_norm"]), rms(k, L["attn_k_norm"])

            def rot(a):
                r = a[..., :ROPE]
                rh = np.concatenate([-r[..., half:], r[..., :half]], -1)       # rotate_half
                c = np.concatenate([cos, cos], -1)[:, None, :]
                sn = np.concatenate([sin, sin], -1)[:, None, :]
                return np.concatenate([r * c + rh * sn, a[..., ROPE:]], -1)
            q, k = rot(q), rot(k)
            k = np.repeat(k, NH // NKV, axis=1)
            v = np.repeat(v, NH // NKV, axis=1)
            s = np.einsum("thd,uhd->htu", q, k) / np.sqrt(HD)
            seen = np.tril(np.ones((T, T), bool))
            if window:   # (a sliding window: keys p with q - window < p <= q)
                seen &= np.arange(T)[None, :] > np.arange(T)[:, None] - window
            s = np.where(seen[None], s, -np.inf)
            p = np.exp(s - s.max(-1, keepdims=True))
            p /= p.sum(-1, keepdims=True)
            o = np.einsum("htu,uhd->thd", p, v) * (1 / (1 + np.exp(-gate)))
            x = x + o.reshape(T, -1) @ L["attn_output"].T
        else:
            mixed = h @ L["in_qkv"].T
            z = (h @ L["in_z"].T).reshape(T, NVH, DV)
            b = h @ L["in_b"].T
            a = h @ L["in_a"].T
            pad = np.concatenate([np.zeros((CONVK - 1, mixed.shape[1])), mixed])
            mixed = silu(sum(L["conv"][:, j][None, :] * pad[j:j + T] for j in range(CONVK)))
            q = mixed[:, :KD].reshape(T, NKH, DK)
            k = mixed[:, KD:2 * KD].reshape(T, NKH, DK)
            v = mixed[:, 2 * KD:].reshape(T, NVH, DV)
            q = q / np.sqrt((q * q).sum(-1, keepdims=True) + 1e-6)
            k = k / np.sqrt((k * k).sum(-1, keepdims=True) + 1e-6)
            q = np.repeat(q, REP, axis=1) / np.sqrt(DK)
            k = np.repeat(k, REP, axis=1)
            g = L["A"][None, :] * np.log1p(np.exp(a + L["dt"][None, :]))
            beta = 1 / (1 + np.exp(-b))
            S = np.zeros((NVH, DK, DV))
            o = np.zeros((T, NVH, DV))
            for t in range(T):
                S = S * np.exp(g[t])[:, None, None]
                kv = np.einsum("hkv,hk->hv", S, k[t])
                delta = (v[t] - kv) * beta[t][:, None]
                S = S + np.einsum("hk,hv->hkv", k[t], delta)
                o[t] = np.einsum("hkv,hk->hv", S, q[t])
            o = rms(o, L["gnorm"]) * silu(z)
            x = x + o.reshape(T, -1) @ L["out"].T
        h = rms(x, L["post_attention_norm"])
        x = x + (silu(h @ L["ffn_gate"].T) * (h @ L["ffn_up"].T)) @ L["ffn_down"].T
    xn = rms(x, hf["norm"])
    return xn if hidden else xn @ hf["lm_head"].T


def syn_H():
    return H


def ext_case(g, s, opt, td, tokens):
    import subprocess
    fails = 0
    want = hf_forward(tokens)
    for layout, slots, tol in (("tl4t13", None, 2e-4), ("tl4t13s4", td / "slots.npz", 0.3)):
        base = dict(opt, layout=layout, drop={1}, **({"slots": str(slots)} if slots else {}))
        d0, d1, d2 = td / f"x0_{layout}", td / f"x1_{layout}", td / f"x2_{layout}"
        cv.convert(g, s, dict(base), d0, d0)                                   # the core alone (as before)
        cv.convert(g, s, dict(base, ext=True), d1, d1)                         # with the extension
        cv.convert(g, s, dict(base, ext=True, ext_only=True), d2, d2)          # the extension alone
        f0, f1 = (d0 / cv.WEIGHTS_NAME).read_bytes(), (d1 / cv.WEIGHTS_NAME).read_bytes()
        fx = (d2 / (cv.WEIGHTS_NAME + ".ext")).read_bytes()
        m1 = ref_27b.Model27(d1 / "model.idx", d1 / cv.WEIGHTS_NAME, whole=True)
        i0, i1 = (d0 / "model.idx").read_bytes(), (d1 / "model.idx").read_bytes()
        core_same = f1[:len(f0)] == f0 and not any(f1[len(f0):len(f1) - len(fx)]) and f1[len(f1) - len(fx):] == fx
        idx_same = i1[:len(i0)] == i0[:224] + bytes([i0[224] | 64]) + i0[225:]
        got = ref_27b.forward(m1, tokens)
        ids = np.sort(m1.ids[:m1.whole_rows])
        err = np.abs(got[:, ids] - want[:, ids]).max() / np.abs(want[:, ids]).max()
        same_top = (got[:, ids].argmax(1) == want[:, ids].argmax(1)).all()
        print(f"--ext ({layout}{', slots' if slots else ''}): core the same bytes ({core_same}), model.idx the same but "
              f"flag 64 ({idx_same}); the whole model's logits differ from the original model's by {err:.2e}, "
              f"top token the same ({same_top})")
        ok = core_same and idx_same and err < tol and (same_top or tol > 1e-3)
        m1.w._mmap.close()
        # loaded as the engine loads it: the core, the whole model in one block and in two
        if layout == "tl4t13":
            exe = ROOT / "build" / "ext_load_test.exe"
            zig = ROOT / "toolchain" / "zig" / "zig.exe"
            r = subprocess.run([str(zig), "cc", "-std=gnu99", "-Wall", "-Wextra", "-g", "-O1", "-I", str(ROOT / "chat"),
                                str(ROOT / "tests" / "ext_load_test.c"), "-o", str(exe)], capture_output=True, text=True)
            ok &= r.returncode == 0 and "warning" not in r.stderr
            if r.returncode == 0:
                out = td / "loaded"
                out.mkdir(exist_ok=True)
                r = subprocess.run([str(exe), str(d1 / "model.idx"), str(d1 / cv.WEIGHTS_NAME), str(out)],
                                   capture_output=True, text=True)
                print(r.stdout.strip())
                ok &= r.returncode == 0
                logits = {}
                for name, whole in (("core", False), ("whole1", True), ("whole2", True)):
                    mm = ref_27b.Model27(d1 / "model.idx", out / f"{name}.bin", whole=whole)
                    logits[name] = ref_27b.forward(mm, tokens)
                    mm.w._mmap.close()
                mc = ref_27b.Model27(d1 / "model.idx", d1 / cv.WEIGHTS_NAME)
                core_ref = ref_27b.forward(mc, tokens)
                mc.w._mmap.close()
                same12 = np.array_equal(logits["whole1"], logits["whole2"]) and np.array_equal(logits["whole1"], got)
                same_core = np.array_equal(logits["core"], core_ref)
                print(f"loaded by chat/engine_view.inc: the whole model in one block and in two, the same logits to "
                      f"the bit ({same12}); the core as the file has it ({same_core})")
                ok &= same12 and same_core
        if not ok:
            fails += 1
            print(f"FAIL: the extension ({layout})")
    return fails


def main():
    fails = 0
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        td = Path(td)
        write_gguf(td / "tiny.gguf")
        order = rng.permutation(VOCAB)[:VOCAB - 12]          # 12 ids "never seen", as the real list leaves some out
        np.save(td / "keep.npy", order)
        g = Gguf(open_source(td / "tiny.gguf"), {cv.PTQ1_0: (128, cv.BLK)})
        s = cv.Shape(g)
        opt = dict(head=448, groups=0, calib=None, safety=1.0, ab8=False, state32=False, drop=set(), layout="t1",
                   keep=str(td / "keep.npy"))
        fails += cv.verify(g, s, opt, tiles_per_matrix=2)
        cv.convert(g, s, opt, td / "out", td / "out")
        m = ref_27b.Model27(td / "out" / "model.idx", td / "out" / cv.WEIGHTS_NAME)
        tokens = [int(t) for t in rng.integers(0, VOCAB, 10)]
        got = ref_27b.forward(m, tokens)
        want = hf_forward(tokens)
        ids = np.sort(m.ids)                               # (the ids the keep list leaves out are not in lm_head)
        got, want = got[:, ids], want[:, ids]
        err = np.abs(got - want).max() / np.abs(want).max()
        same_top = (got.argmax(1) == want.argmax(1)).all()
        print(f"logits of {len(tokens)} positions: largest difference {err:.2e} of the largest logit; "
              f"the same top token everywhere: {same_top}")
        if not (err < 2e-4 and same_top):
            fails += 1
            print("FAIL: the engine's arithmetic on the converted file does not match the original model")
        m.w._mmap.close()   # (Windows keeps open files from being deleted)
        # kernels-27b's tl4 layout (t7 codes), when its packer is at hand (GARLIC_TERN = the folder of its tern.py)
        try:
            cv.tern_module()
            have_tern = True
        except ImportError:
            have_tern = False
            print("tl4: pc/tern.py not found (GARLIC_TERN): skipped")
        # (rounded scales are lossy: on this model's uniformly random scales they are only reported; their
        # encoding is checked exactly by verify, their loss on the real model is measured in the cloud)
        for layout, tol in (("tl4t7", 2e-4), ("tl4t13", 2e-4), ("tl4t13s8", None), ("tl4t13s4", None)):
            if not have_tern:
                break
            opt3 = dict(opt, layout=layout)
            fails += cv.verify(g, s, opt3, tiles_per_matrix=2)
            cv.convert(g, s, opt3, td / layout, td / layout)
            m3 = ref_27b.Model27(td / layout / "model.idx", td / layout / cv.WEIGHTS_NAME)
            got3 = ref_27b.forward(m3, tokens)[:, ids]
            err3 = np.abs(got3 - want).max() / np.abs(want).max()
            same3 = (got3.argmax(1) == want.argmax(1)).mean()
            print(f"{layout}: logits differ by {err3:.2e} of the largest, the same top token in {same3:.0%} of positions"
                  + (" (rounded scales: not exact)" if layout.endswith(("s8", "s4")) else ""))
            if tol is not None and not err3 < tol:
                fails += 1
                print(f"FAIL: the {layout} layout")
            m3.w._mmap.close()
        # the tl4 codes made a tile at a time (PACK_ROWS: lm_head's 107 712 rows at once took > 4 GiB): the same file
        if have_tern:
            keep_rows, cv.PACK_ROWS = cv.PACK_ROWS, cv.TILE
            cv.convert(g, s, dict(opt, layout="tl4t13s4"), td / "pieces", td / "pieces")
            cv.PACK_ROWS = keep_rows
            same_p = (td / "pieces" / cv.WEIGHTS_NAME).read_bytes() == (td / "tl4t13s4" / cv.WEIGHTS_NAME).read_bytes()
            print(f"tl4t13s4 with the codes made {cv.TILE} rows at a time: the same file ({same_p})")
            if not same_p:
                fails += 1
                print("FAIL: tl4 codes made in pieces")
        # a sliding window of 64 positions on the full-attention layer (layer 3), over a prompt of 100 tokens
        optw = dict(opt, window={3}, window_size=64)
        cv.convert(g, s, optw, td / "win", td / "win")
        mw = ref_27b.Model27(td / "win" / "model.idx", td / "win" / cv.WEIGHTS_NAME)
        long_toks = [int(t) for t in rng.integers(0, VOCAB, 100)]
        gw = ref_27b.forward(mw, long_toks)[:, ids]
        ww = hf_forward(long_toks, window=64)[:, ids]
        wf = hf_forward(long_toks)[:, ids]
        errw = np.abs(gw - ww).max() / np.abs(ww).max()
        moved = np.abs(ww - wf).max() / np.abs(wf).max()
        print(f"window of 64 on layer 3, 100 tokens: logits differ by {errw:.2e} from the original with the same "
              f"window (the window itself moves them by {moved:.2e}); model.idx says {mw.window} / {mw.wmask:#x}")
        if not (errw < 2e-4 and moved > 1e-3 and mw.window == 64 and mw.wmask == 1):
            fails += 1
            print("FAIL: the sliding window")
        mw.w._mmap.close()

        # lm_head with a slot (--slots): base + the chat pack; the code pack swapped in by its codes, 4-bit scales and
        # row floats gives the same bytes as lm_head made with the code pack, and swapping back gives the first ones
        if have_tern:
            keep = np.load(td / "keep.npy")
            base, chat = keep[:192], keep[192:320]
            code = np.concatenate([chat[:70], keep[320:378]])   # (70 ids in both packs: 64 of them stay in place)
            np.savez(td / "slots.npz", base=base, chat_slot=chat, code_slot=code)
            opts = dict(opt, layout="tl4t13s4", slots=str(td / "slots.npz"))
            cv.convert(g, s, opts, td / "packs", td / "packs")
            mp = ref_27b.Model27(td / "packs" / "model.idx", td / "packs" / cv.WEIGHTS_NAME)
            pk = opts["_packs"]
            hb = mp.head_idx
            head0 = mp.raw(hb)
            lay = cv.LAYOUTS["tl4t13s4"]()
            table = np.frombuffer(head0[-64:], np.float32)   # (the 16 multipliers, last)
            rows = cv.Rows(g)
            rows.load("output.weight")
            want_code = lay.pack(cv.matrix_rows(rows, [("output.weight", int(t)) for t in
                                                       np.concatenate([base, pk["code"]])], syn_H(), None), syn_H(), table)
            ok_ = mp.pack_r0 == len(base) + 64 and mp.pack_rows == len(chat) - 64
            mp.set_pack("code")
            ok_ &= mp.raw(hb) == want_code.tobytes()
            ok_ &= np.array_equal(mp.ids[len(base):len(base) + len(chat)], pk["code"])
            got_code = ref_27b.forward(mp, tokens)
            want_l = hf_forward(tokens)
            cids = np.sort(np.concatenate([base, pk["code"]]))
            errp = np.abs(got_code[:, cids] - want_l[:, cids]).max() / np.abs(want_l[:, cids]).max()
            mp.set_pack("chat")
            ok_ &= mp.raw(hb) == head0
            print(f"lm_head slot: the code pack swapped in = lm_head made with it ({ok_}); its logits differ by {errp:.2e} "
                  f"(4-bit scales); swapped back = the first bytes")
            if not (ok_ and errp < 0.3):
                fails += 1
                print("FAIL: lm_head's packs")
            mp.w._mmap.close()
        # the extension (--ext): a Gated DeltaNet layer left out of the core, back in the whole model with lm_head whole.
        # The core is the same bytes as without --ext; --ext-only writes the extension alone; the whole model's
        # logits are the original model's; and loaded by the engine's code (chat/engine_view.inc, in
        # tests/ext_load_test.c) in one block of GPU memory and in two, the same logits to the bit.
        if have_tern:
            fails += ext_case(g, s, opt, td, tokens)
        # lm_head with groups and probes: margins from measured hidden states (here the original model's), then on
        # other prompts every group that holds a row within min-p of the top must be flagged by its probe
        calib = np.concatenate([hf_forward([int(t) for t in rng.integers(0, VOCAB, 12)], hidden=True)
                                for _ in range(8)]).astype(np.float32)
        np.save(td / "calib.npy", calib)
        opt2 = dict(opt, head=384, groups=64, calib=str(td / "calib.npy"))
        cv.convert(g, s, opt2, td / "out2", td / "out2")
        m2 = ref_27b.Model27(td / "out2" / "model.idx", td / "out2" / cv.WEIGHTS_NAME)
        got2 = ref_27b.forward(m2, tokens)[:, ids]
        err2 = np.abs(got2 - want).max() / np.abs(want).max()
        hb = m2.head_idx
        margins = m2.f32(hb + 2)
        first = np.frombuffer(m2.raw(hb + 4), np.uint32)
        test_h = np.concatenate([hf_forward([int(t) for t in rng.integers(0, VOCAB, 12)], hidden=True)
                                 for _ in range(3)]).astype(np.float32)
        head = m2.mm(hb, test_h)                       # resident rows, then the probes
        full = m2.lm_head_all(test_h)                  # every token
        rare_l = full[:, m2.ids[m2.head_res:]]         # the rare rows, in the file's (grouped) order
        missed = flagged = 0
        for t in range(len(test_h)):
            floor_ = head[t, :m2.head_res].max()   # (greedy: the floor is the top)
            for gi in range(64):
                a, b = first[gi], first[gi + 1]
                if b <= a:
                    continue
                need = rare_l[t, a:b].max() >= floor_
                flag = head[t, m2.head_res + gi] + margins[gi] >= floor_
                flagged += flag
                missed += need and not flag
        print(f"groups: logits differ by {err2:.2e}; on prompts the margins did not see, {flagged} group checks "
              f"flagged, {missed} groups missed that held a winner")
        if not (err2 < 2e-4) or missed > 0.05 * len(test_h):
            fails += 1
            print("FAIL: lm_head's groups")
        m2.w._mmap.close()
        g.src.f.close()
    print("ref27 synthetic test:", "ok" if not fails else f"{fails} failed")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
