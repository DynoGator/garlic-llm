"""Memory budget of the 27B mode on a base PS4: what the engine (chat/engine.c with GARLIC_27B) lays out for
Ternary Bonsai 2.5 27B, line by line, for each combination of savings and 8K / 16K / 32K of context.

The tensor shapes and sizes come from the GGUF's header (pc/gguf_read.py; over HTTP with --cache, nothing else is
downloaded). The engine's own buffers follow engine_init() line by line; the same formulas give 4227.5 MiB for the 9B
of 1.22 at 32K (measured on the console: 4229).

Memory of the app on a base PS4 (chat/mem/mem_param.c; measured 2026-11-14 and 2026-11-29):
  5248 MiB in all = direct + declared flexible + 64 the kernel keeps;
  of the direct memory: 16 for the two frame buffers, 32 for the screen copies (ui.c SCR_POOL), 32 left for the
  system's dialogs (eng_margin_mb), up to 2 lost to the 2 MiB steps of reserve_garlic -> the engine's block.

  python budget_27b.py                 -> the table (markdown) for the default flexible memory
  python budget_27b.py --flex=96       -> another declared flexible memory (MiB)
  python budget_27b.py --losses=FILE   -> measured quality losses per saving (JSON, see LOSSES below) in the table
  python budget_27b.py --gguf=URL|PATH --cache=DIR   -> shapes from that GGUF instead of the built-in ones
"""

import itertools
import json
import sys
from pathlib import Path

MIB = 1 << 20
APP_TOTAL = 5248            # base PS4 (PS4 Pro in Neo mode: 5888)
KERNEL_FLEX = 64            # the flexible memory the kernel adds to the declared one
FRAMEBUFFERS = 16           # 2 x 1920 x 1080 x 4, in 2 MiB steps (main.c video_init)
SCREEN_POOL = 32            # ui.c SCR_POOL
DIALOG_MARGIN = 32          # eng_margin_mb = 64 - ui_screen_pool_mb()
STEP_SLACK = 2              # reserve_garlic takes the block in 2 MiB steps
FLEX_DEFAULT = 96           # declared flexible memory of the 27B mode: malloc (~70: fonts, tokenizer, history,
                            # embedding row cache) + Python's heap (16 MiB, its fallback size) + its stack (8)

# Shapes of Ternary Bonsai 2.5 27B (read from the GGUF header on 2026-11-30; --gguf reads them again)
SHAPE = dict(n_layers=64, hidden=5120, inter=17408, n_heads=24, n_kv=4, head_dim=256, rope_dim=64, vocab=248320,
             n_kh=16, n_vh=48, dk=128, dv=128, conv_k=4, full_every=4, had_block=1024)

PF_ROWS = 32                # chat/engine.c PF_ROWS (prompt tokens per batch)
STEPS_PER_SUBMIT = 40
DCB = KARGS = 4 * MIB
KERNELS_CODE = 0.25 * MIB   # the 27B's kernels.bin (estimate until kernels-27b's matrices are in)
KERN_WORK = 5 * MIB         # the ternary products' own buffers (int8 activations, split-K parts): estimate
GROUP = 128                 # ternary weights per scale


def full_layers(s):
    return [i for i in range(s["n_layers"]) if i % s["full_every"] == s["full_every"] - 1]


def gdn_layers(s):
    return [i for i in range(s["n_layers"]) if i % s["full_every"] != s["full_every"] - 1]


def matrices(s):
    """(rows, cols) of every ternary matrix of one full-attention layer and one GDN layer, as the engine holds them."""
    H, F, hd = s["hidden"], s["inter"], s["head_dim"]
    vd, kd = s["n_vh"] * s["dv"], s["n_kh"] * s["dk"]
    full = [(2 * s["n_heads"] * hd + 2 * s["n_kv"] * hd, H),   # q | k | v | gate
            (H, s["n_heads"] * hd),                            # o
            (2 * F, H), (H, F)]                                # gate | up, down
    gdn = [(2 * kd + 2 * vd, H),                               # q | k | v | z
           (H, vd),                                            # out
           (2 * F, H), (H, F)]
    return full, gdn


def tern_bytes(rows, cols, bpw_trits, scale_bits):
    """A ternary matrix: trits at bpw_trits bits per weight (1.625 = PTQ1_0, and kernels-27b's exact "t13": two codes of
    4 trits in 13 bits; 1.5 = the codebook) and one scale of scale_bits per 128 weights (8 bits: u8 times one float per
    row, the kernels' srow)."""
    w = rows * cols
    return w * bpw_trits / 8 + w // GROUP * scale_bits / 8 + (rows * 4 if scale_bits in (4, 8) else 0) + \
        (16 * 4 if scale_bits == 4 else 0)


def budget(s, ctx, opt):
    """MiB per line item of the engine's block for a context of ctx positions and the options in opt:
    scales 16 / 8; trits 1.625 / 1.5 (codebook); drop = GDN layers left out; head = lm_head rows in GPU memory
    (the rest on the disk) and groups = probe rows for the rare ones; state 32 / 16 (DeltaNet state in fp32 / fp16);
    kv = (k bits, v bits) of the TurboQuant cache; ab = bits of the alpha / beta projections (32, 16, 8); state 8: the
    DeltaNet state in int8 with a float per row; win = (layers, positions): that many full-attention layers keep only
    the last positions in their cache (a sliding window);
    snap = the state after the system prompt kept; think = "Pensar"'s state copy kept."""
    H = s["hidden"]
    nfull = len(full_layers(s))
    ngdn = len(gdn_layers(s)) - opt["drop"]
    fm, gm = matrices(s)
    out = {}
    tb = lambda r, c: tern_bytes(r, c, opt["trits"], opt["scales"])
    out["capas ternarias (atención completa)"] = nfull * sum(tb(r, c) for r, c in fm)
    out["capas ternarias (GDN)"] = ngdn * sum(tb(r, c) for r, c in gm)
    vd = s["n_vh"] * s["dv"]
    conv_n = 2 * s["n_kh"] * s["dk"] + vd
    ab = 2 * s["n_vh"] * H * opt["ab"] / 8 + (2 * s["n_vh"] * 4 if opt["ab"] == 8 else 0)
    small = ngdn * (ab + conv_n * s["conv_k"] * 4 + 3 * s["n_vh"] * 4 + s["dv"] * 4)   # alpha|beta, conv, A, dt, gnorm
    small += (nfull + ngdn) * 2 * H * 4 + nfull * 2 * s["head_dim"] * 4 + H * 4      # norms
    out["alpha/beta, conv, normas"] = small
    nhead = min(opt["head"], s["vocab"])
    if opt.get("coarse"):   # (idea 4: the rows past the resident ones in a coarse copy, a float each; exact rows
        nrare = KEEP - nhead   #  of the candidates read from the disk)
        out[f"lm_head tosco ({nrare // 1024}K filas a {opt['coarse']} bits por peso)"] = \
            nrare * (H * opt["coarse"] / 8 + 4)
    out["lm_head en la GPU (%s filas + %d sondas)" % (f"{nhead // 1024}K" if nhead < s["vocab"] else "todas",
                                                       opt["groups"] if nhead < s["vocab"] else 0)] = \
        tb(nhead + (opt["groups"] if nhead < s["vocab"] else 0), H)   # (one scale table for the tensor, not a row)
    kb, vb = opt["kv"]
    per_pos = nfull * s["n_kv"] * ((s["head_dim"] * kb // 8 + 4) + (s["head_dim"] * vb // 8 + 4))
    nblk = max(1, ctx // 8192)
    nwin, wpos = opt.get("win", (0, 0))
    out[f"caché KV ({kb}/{vb} bits, {ctx // 1024}K" + (f"; {nwin} capas con ventana de {wpos // 1024}K)" if nwin else ")")] =         (nblk * 8192 * (nfull - nwin) + min(wpos + 64, nblk * 8192) * nwin) * per_pos / nfull   # (a ring: W + 64)
    # (int8: a float per group of state8_group values of a row of dv; nube-27b's "g32": 32, KL 0.0038 at 16K)
    st = ngdn * s["n_vh"] * s["dk"] * s["dv"] * opt["state"] / 8 +         (ngdn * s["n_vh"] * s["dk"] * (s["dv"] // opt.get("state8_group", s["dv"])) * 4 if opt["state"] == 8 else 0)
    conv_state = ngdn * ((conv_n * 12 + 255) // 256 * 256)
    out[f"estado DeltaNet ({'int8' if opt['state'] == 8 else 'fp%d' % opt['state']}) + conv"] = st + conv_state
    if opt["snap"]:
        out["estado tras el prompt de sistema"] = st + conv_state + H * 4
    if opt["think"]:
        out["copia del estado de «Pensar»"] = st + conv_state + H * 4
    part_seq = max(ctx, 8192 * opt.get("tq_blocks", 4))   # (attn_part: 512 blocks; the 27B's kernels: 256)
    acts = 2 * H * 4 + max(s["n_heads"] * s["head_dim"], vd) * 4
    acts += s["n_heads"] * (part_seq // 64) * (s["head_dim"] + 2) * 4                 # attn_part
    acts += s["inter"] * 4 + (max(s["inter"], H) // 32 * 4 + 4096)                   # hmlp, bsum
    acts += max(2 * PF_ROWS, STEPS_PER_SUBMIT) * H * 4                                # staging
    acts += (2 * s["n_heads"] + 2 * s["n_kv"]) * s["head_dim"] * 4                    # qkv
    acts += (conv_n + vd + 2 * s["n_vh"] + 64) * 4 + 3 * H * 4 + 2 * s["inter"] * 4    # lin, o, down, gu
    acts += (nhead + opt["groups"]) * 4 + 256 + 4096 * 4                               # logits, last, history
    acts += 2 * PF_ROWS * H * 4 + PF_ROWS * 2 * s["inter"] * 4 + PF_ROWS * s["inter"] * 4   # pf_x, pf_xn, pf_a, pf_h
    acts += PF_ROWS * s["inter"] * 4 + 28672 * 4                                       # rotated x, Hadamard signs
    acts += 0 if opt.get("rope_free") else ctx * s["rope_dim"] * 4                    # RoPE table (or 32 frequencies)
    out["activaciones, RoPE, búferes del prompt"] = acts
    out["comandos, argumentos, código, trabajo de los productos"] = DCB + KARGS + KERNELS_CODE + KERN_WORK
    return {k: v / MIB for k, v in out.items()}


KEEP = 248070   # lm_head's rows in all (pc/vocab_order_27b.npy)

# R1 as the console measured it (1/12: 5056 of 5070 MiB used, lean build, 64 MiB of flexible memory, 16K, 64K rows of
# lm_head): the formulas below say 10 MiB more used and a block 2 MiB larger, so they are 8 MiB pessimistic there.
R1 = dict(scales=4, trits=1.625, drop=1, head=65536, groups=0, state=16, kv=(3, 3), ab=8, snap=False, think=False,
          win=(8, 2048), tq_blocks=2, rope_free=True)
R1_MEASURED_USED, R1_MEASURED_BLOCK = 5056, 5070


def row_bytes(opt):
    """One resident row of lm_head: its trits, its block scales and the row's float (srow)."""
    H = SHAPE["hidden"]
    return H * opt["trits"] / 8 + H // GROUP * opt["scales"] / 8 + (4 if opt["scales"] in (4, 8) else 0)


def rows_plan(s=SHAPE, flex=64, ctx=16384):
    """How many rows of lm_head fit at 16K with R1 and the savings nube-27b measured as harmless, in the lean build and
    the normal one: the formulas corrected by what the console measured for R1 (5056 of 5070 MiB used), 2 MiB kept
    free, rows in multiples of 64. Ruled out by measurement (1/12): 9-10 windowed layers (recall 18/17 of 24 against
    21-22 with 8), the coarse copy of the rare rows (more MiB than the same rows exact) and the KV at K2/V3."""
    corr = (sum(budget(s, ctx, R1).values()) - R1_MEASURED_USED) + (R1_MEASURED_BLOCK - block_mib(flex, True))
    g32 = dict(state=8, state8_group=32)
    plans = [("R1 como se midió (8 capas con ventana, estado fp16)", {}),
             ("+ estado int8 g32", g32),
             ("+ empaquetado de 1,6 bits", dict(trits=1.6)),
             ("+ estado int8 g32 + 1,6 bits", dict(g32, trits=1.6))]
    print(f"Filas de lm_head a {ctx // 1024}K con R1, 8 capas con ventana ({flex} MiB de flexible; las fórmulas "
          f"corregidas en {corr:+.0f} MiB por lo medido en la consola; 2 MiB de margen; múltiplos de 64)\n")
    print("| Receta | Libre con 64K filas, ligero / normal (MiB) | Filas, paquete ligero | Filas, paquete normal |")
    print("|---|---:|---:|---:|")
    out = []
    for name, ch in plans:
        opt = dict(R1, **ch)
        rb = row_bytes(opt)
        used = sum(budget(s, ctx, opt).values()) - corr
        cells, rows = [], []
        for lean in (True, False):
            free = block_mib(flex, lean) - used
            cells.append(f"{free:+.0f}")
            rows.append(65536 + int((free - 2) * MIB / rb) // 64 * 64 if free > 2 else 0)
        fmt = lambda r: f"{r:,} ({r / 1024:.1f}K)".replace(",", " ") if r else "no cabe"
        print(f"| {name} | {cells[0]} / {cells[1]} | {fmt(rows[0])} | {fmt(rows[1])} |")
        out.append((name, rows))
    print("\n(Una fila exacta: %.0f B con t13 + escalas de 4 bits, %.0f con 1,6 bits; el estado int8 g32 son %.1f MiB "
          "menos que fp16 en las %d capas DeltaNet de R1; el empaquetado de 1,6 bits, ~20 %% más lento en las matrices.)" %
          (row_bytes(R1), row_bytes(dict(R1, trits=1.6)),
           budget(s, ctx, R1)["estado DeltaNet (fp16) + conv"] - budget(s, ctx, dict(R1, **g32))["estado DeltaNet (int8) + conv"],
           len(gdn_layers(s)) - R1["drop"]))
    return out


# The engine as the console measured it at 16K on 1/12 (8a34496 + 236235b): R1 with the int8 state (g32), lm_head's
# slot (107 712 rows), the lean build with 64 MiB of flexible memory: 5068 of a 5070 MiB block used.
NOW = dict(R1, head=107712, state=8, state8_group=32)
NOW_USED, NOW_BLOCK = 5068, 5070
NORMAL_UI = 34    # the lean build's savings given back at start-up (screen copies 32, dialogs 32, kernel arguments 4)
PYTHON = 24       # MicroPython's heap (16) and stack (8), from CPU-cached direct memory instead of malloc
PACK_SLACK = 4    # each tensor whole in one block: what the second block may leave unused

# The MTP head of Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf (blk.64: one full-attention layer, its MLP, eh_proj and
# norms; lm_head and the embeddings shared with the model), as published (Q4_0) and as t13 with 4-bit scales.
MTP_Q4_MIB = 238983168 / MIB


def mtp_mib(s, opt):
    H, F, hd = s["hidden"], s["inter"], s["head_dim"]
    mats = [(2 * s["n_heads"] * hd, H), (s["n_kv"] * hd, H), (s["n_kv"] * hd, H), (H, s["n_heads"] * hd),
            (F, H), (F, H), (H, F), (H, 2 * H)]
    return sum(tern_bytes(r, c, opt["trits"], opt["scales"]) for r, c in mats) / MIB + 4 * H * 4 / MIB


def ext_plan(s=SHAPE):
    """What fits with a second block of direct memory of 320 to 512 MiB (ext_mem_open), on top of the block the engine
    has today: the formulas corrected by what the console measured (NOW_USED of NOW_BLOCK)."""
    corr = sum(budget(s, 16384, NOW).values()) - NOW_USED

    def used(ctx, **ch):
        return sum(budget(s, ctx, dict(NOW, **ch)).values()) - corr

    base16 = used(16384)
    full = dict(head=KEEP, drop=0)
    mtp_t13 = mtp_mib(s, NOW)
    kv1 = lambda ctx: ctx * 2 * s["n_kv"] * (s["head_dim"] * 3 // 8 + 4) / MIB   # the head's one layer of cache
    spec = 8.0   # drafts' journal and the rows' logits (varias-fichas-27b.md §3)
    print("Segundo bloque: lo que cabe (MiB; las fórmulas corregidas en %+.1f por lo medido el 1/12: %d de %d)\n" %
          (-corr, NOW_USED, NOW_BLOCK))
    print("| Partida | MiB |\n|---|---:|")
    rows = [("Hoy (16K, sin la capa 14, 107 712 filas, ligero): libre", NOW_BLOCK - base16),
            ("+ vocabulario entero en la GPU (248 070 filas)", used(16384, head=KEEP) - base16),
            ("+ la capa 14", used(16384, drop=0) - base16),
            ("+ modo normal (copias de pantalla, diálogos y argumentos como en el normal)", NORMAL_UI),
            ("+ Python (montón y pila en memoria directa)", PYTHON),
            ("+ 32K (KV de las 8 capas sin ventana y su búfer de partes)", used(32768, **full) - used(16384, **full)),
            ("+ 16K sin ventana (las 16 capas enteras)", used(16384, win=(0, 0), **full) - used(16384, **full)),
            ("+ estado tras el prompt de sistema", used(16384, snap=True, **full) - used(16384, **full)),
            ("+ copia del estado de «Pensar»", used(16384, think=True, **full) - used(16384, **full)),
            ("+ cabeza MTP como viene (Q4_0) + su caché a 32K + borradores", MTP_Q4_MIB + kv1(32768) + spec),
            ("+ cabeza MTP en t13 + su caché a 32K + borradores", mtp_t13 + kv1(32768) + spec)]
    for name, v in rows:
        print(f"| {name} | {v:+.1f} |")
    combos = [
        ("A. vocabulario entero + capa 14 + modo normal, 16K", used(16384, **full) + NORMAL_UI),
        ("B. A + estado del prompt de sistema", used(16384, snap=True, **full) + NORMAL_UI),
        ("C. A + Python", used(16384, **full) + NORMAL_UI + PYTHON),
        ("D. A a 32K", used(32768, **full) + NORMAL_UI),
        ("E. D + estado del prompt de sistema", used(32768, snap=True, **full) + NORMAL_UI),
        ("F. A a 16K sin ventana", used(16384, win=(0, 0), **full) + NORMAL_UI),
        ("G. sueño: D + MTP en t13", used(32768, **full) + NORMAL_UI + mtp_t13 + kv1(32768) + spec),
        ("H. sueño: D + MTP como viene (Q4_0)", used(32768, **full) + NORMAL_UI + MTP_Q4_MIB + kv1(32768) + spec),
        ("J. A + MTP como viene (Q4_0), 16K", used(16384, **full) + NORMAL_UI + MTP_Q4_MIB + kv1(16384) + spec),
        ("K. A + MTP en t13, 16K", used(16384, **full) + NORMAL_UI + mtp_t13 + kv1(16384) + spec),
        ("I. H + estado del prompt de sistema + Python",
         used(32768, snap=True, **full) + NORMAL_UI + PYTHON + MTP_Q4_MIB + kv1(32768) + spec)]
    exts = (320, 384, 448, 512)
    print("\n| Combinación | Necesita | " + " | ".join(f"{e} MiB" for e in exts) + " |")
    print("|---|---:|" + "---:|" * len(exts))
    for name, need in combos:
        cells = [(NOW_BLOCK + e - PACK_SLACK) - need for e in exts]
        print(f"| {name} | {need:,.0f} | ".replace(",", " ") +
              " | ".join(f"{c:+.0f}" + (" ✔" if c >= 0 else "") for c in cells) + " |")
    print(f"\n(Sobra (+) o falta (−) con el primer bloque de {NOW_BLOCK} MiB, el segundo de cada tamaño y {PACK_SLACK} MiB "
          f"de holgura por tensores enteros. MTP en t13: {mtp_t13:.1f} MiB de pesos; como viene: {MTP_Q4_MIB:.1f}.)")


def block_mib(flex, lean=False):
    """The engine's block; lean: build_chat.py --27b --lean (screen copies and dialogs 16 MiB each, 2 MiB of kernel
    arguments: +34 MiB, the two screen copies that leave go to malloc)."""
    return APP_TOTAL - KERNEL_FLEX - flex - FRAMEBUFFERS - SCREEN_POOL - DIALOG_MARGIN - STEP_SLACK + (34 if lean else 0)


BASE = dict(scales=16, trits=1.625, drop=0, head=1 << 30, groups=0, state=32, kv=(4, 4), ab=32, snap=False, think=False)

# The savings, from the safest to the riskiest; each recipe adds one to the one before.
#  - "sin pérdida": the same model bit for bit (the trits in kernels-27b's t13, at PTQ1_0's density: 1.6 bits would
#    save 72 MiB more but costs the kernels twice the instructions; lm_head's rare rows on the disk, read when the
#    check asks for them), or as good as (alpha / beta in fp16);
#  - the others change the numbers a little (scales, state, cache) or a lot (layers, codebook): nube-27b measures them.
STEPS = [
    ("sin pérdida: trits t13 (la densidad de PTQ1_0), lm_head 64K en la GPU (+1024 sondas), alpha/beta fp16",
     dict(trits=1.625, ab=16, head=65536, groups=1024)),
    ("+ escalas de 8 bits (y alpha/beta int8)", dict(scales=8, ab=8)),
    ("+ escalas de 4 bits con tabla (en vez de 8)", dict(scales=4)),
    ("+ estado DeltaNet fp16", dict(state=16)),
    ("+ KV 3 bits", dict(kv=(3, 3))),
    ("+ KV K 2 / V 3 bits", dict(kv=(2, 3))),
    ("+ lm_head 32K en la GPU", dict(head=32768, groups=1024)),
    ("+ quitar 2 capas GDN", dict(drop=2)),
    ("+ quitar 4 capas GDN", dict(drop=4)),
]
CODEBOOK = ("libro de códigos de 1,5 bits", dict(trits=1.5))

# Quality losses measured by nube-27b (--losses=FILE, JSON {key: "text"}), shown next to the recipe that adds them
LOSSES_KEYS = {"sin pérdida": "lossless", "escalas de 8 bits": "scales8", "escalas de 4 bits": "scales4",
               "estado DeltaNet fp16": "state16",
               "KV 3 bits": "kv3", "KV K 2 / V 3": "kv23", "lm_head 32K": "head32k", "quitar 2 capas": "drop2",
               "quitar 4 capas": "drop4", "libro de códigos": "codebook"}


def recipes():
    out, opt = [("todo como viene (escalas fp16, estado fp32, KV 4 bits, lm_head entero)", dict(BASE))], dict(BASE)
    for name, change in STEPS:
        opt = dict(opt, **change)
        out.append((name, dict(opt)))
    # the codebook instead of dropped layers: on top of «KV K 2 / V 3 bits» (all layers)
    out.append(("«KV K 2 / V 3» + " + CODEBOOK[0] + " (sin quitar capas)", dict(out[6][1], **CODEBOOK[1])))
    return out


def fmt(x, signed=False):
    t = f"{abs(x):,.0f}".replace(",", " ")
    return ("+" if x >= 0 else "−") + t if signed else t


def table(s, flex, losses):
    blk = block_mib(flex)
    print(f"Flexible declarada {flex} MiB → bloque del motor {APP_TOTAL} − {KERNEL_FLEX} − {flex} − {FRAMEBUFFERS} − "
          f"{SCREEN_POOL} − {DIALOG_MARGIN} − {STEP_SLACK} = **{blk} MiB**\n")
    print("| Receta (cada fila suma la anterior) | 8K | 16K | 32K | Pérdida medida (nube-27b) |")
    print("|---|---:|---:|---:|---|")
    for name, opt in recipes():
        cells = []
        for ctx in (8192, 16384, 32768):
            total = sum(budget(s, ctx, opt).values())
            left = blk - total
            cells.append(f"{fmt(total)} ({fmt(left, True)})" + (" ✔" if left >= 0 else ""))
        loss = "; ".join(v for k, v in losses.items() if any(LOSSES_KEYS[w] == k for w in LOSSES_KEYS if w in name))
        print(f"| {name} | " + " | ".join(cells) + f" | {loss or '—'} |")
    print("\n(total del motor en MiB; entre paréntesis lo que sobra (+) o falta (−); ✔ = cabe)\n")


def items(s, flex, label, opt, ctx):
    print(f"**{label}** (MiB):\n")
    print("| Partida | MiB |\n|---|---:|")
    b = budget(s, ctx, opt)
    for k, v in b.items():
        print(f"| {k} | {f'{v:,.1f}'.replace(',', ' ')} |")
    print(f"| **total** | **{sum(b.values()):,.1f}** |".replace(",", " "))
    print(f"| bloque del motor (flexible {flex}) | {block_mib(flex)} |\n")


def shape_from_gguf(where, cache):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from gguf_read import Gguf, open_source
    g = Gguf(open_source(where, cache), {143: (128, 28), 142: (128, 34)})
    m, a = g.meta, g.meta["general.architecture"]
    s = dict(SHAPE)
    s.update(n_layers=m[f"{a}.block_count"], hidden=m[f"{a}.embedding_length"], inter=m[f"{a}.feed_forward_length"],
             n_heads=m[f"{a}.attention.head_count"], n_kv=m[f"{a}.attention.head_count_kv"],
             head_dim=m[f"{a}.attention.key_length"], rope_dim=m[f"{a}.rope.dimension_count"],
             n_kh=m[f"{a}.ssm.group_count"], n_vh=m[f"{a}.ssm.time_step_rank"], dk=m[f"{a}.ssm.state_size"],
             dv=m[f"{a}.ssm.inner_size"] // m[f"{a}.ssm.time_step_rank"], conv_k=m[f"{a}.ssm.conv_kernel"],
             full_every=m[f"{a}.full_attention_interval"], had_block=m.get("prism.hadamard.block_size", 0),
             vocab=g.tensors["output.weight"].rows)
    # the sizes the GGUF gives agree with this file's formulas (PTQ1_0: 1.625 bits of trits + 16 of scale per 128)
    fm, gm = matrices(s)
    t = g.tensors
    gguf_layers = sum(x.nbytes for n, x in t.items() if n.startswith("blk.") and x.type == 143)
    mine = len(full_layers(s)) * sum(tern_bytes(r, c, 1.625, 16) for r, c in fm) + \
        len(gdn_layers(s)) * sum(tern_bytes(r, c, 1.625, 16) for r, c in gm)
    print(f"(GGUF: {gguf_layers / MIB:.2f} MiB of ternary layer weights; the formulas: {mine / MIB:.2f})")
    return s


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    arg = lambda k, d=None: next((a.split("=", 1)[1] for a in sys.argv if a.startswith(f"--{k}=")), d)
    s = shape_from_gguf(arg("gguf"), arg("cache")) if arg("gguf") else SHAPE
    losses = json.loads(Path(arg("losses")).read_text(encoding="utf-8")) if arg("losses") else {}
    if "--ext" in sys.argv:   # a second block of direct memory (ext_mem_open): what fits with 320 to 512 MiB
        ext_plan(s)
        return
    if "--rows" in sys.argv:   # how many rows of lm_head fit with R1 and each saving
        rows_plan(s, int(arg("flex", 64)))
        return
    flexes = [int(arg("flex"))] if arg("flex") else [FLEX_DEFAULT, 64]
    for flex in flexes:
        table(s, flex, losses)
    r = recipes()
    items(s, flexes[0], "Todo como viene, 16K", r[0][1], 16384)
    items(s, flexes[0], "Sin pérdida + escalas 4 con tabla + estado fp16 + KV 3 bits, 16K", r[5][1], 16384)


if __name__ == "__main__":
    main()
