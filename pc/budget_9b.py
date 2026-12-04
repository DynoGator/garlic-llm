"""Memory budget of the 9B (Qwen3.5-9B, q4s) on a base PS4, with and without a second block of direct memory:
what chat/engine.c lays out, line by line, at 32K and at 64K of context, and what the second block's 512 MiB buy.

The shapes and sizes come from chat/assets_9b/model.idx and mtp.idx; the engine's own buffers follow engine_init()
and spec_layout() line by line. Measured on the console at 32K (no second block): model ready 4228 MiB of a
4654 MiB block, the voice's T3 321 MiB after it, the dictation's work memory 55 MiB, 50 MiB free.

Memory of the app on a base PS4 (chat/mem/mem_param.c): 5248 MiB in all = direct + declared flexible (448: the
dictation's weights, Python, malloc) + 64 the kernel keeps; of the direct memory, 16 for the frame buffers, 32 for the
screen copies, 32 left to the system's dialogs, up to 2 lost to the 2 MiB steps -> the engine's block.

  python budget_9b.py              -> the tables (markdown)
  python budget_9b.py --ext=384    -> another size of the second block (MiB)
"""

import struct
import sys
from pathlib import Path

MIB = 1 << 20
HERE = Path(__file__).resolve().parent
ASSETS = HERE.parent / "chat" / "assets_9b"

APP_TOTAL, KERNEL_FLEX, FLEX = 5248, 64, 448
FRAMEBUFFERS, SCREEN_POOL, DIALOG_MARGIN, STEP_SLACK = 16, 32, 32, 2
BLOCK = APP_TOTAL - KERNEL_FLEX - FLEX - FRAMEBUFFERS - SCREEN_POOL - DIALOG_MARGIN - STEP_SLACK   # 4654
T3_MIB = 321.0          # measured: the voice's first half, loaded after the model (its weights: 273 MiB, lent to the
T3_LENT = 273.0         #   MTP head while there is no voice mode)
DICT_MIB = 55.0         # measured: the dictation's work memory (it also holds "Pensar"'s / the API's state copy)
TAIL_MIB = 376          # main.c eng_tail_mb: what must stay free after the model for those two
MEASURED_32K = 4228.0   # GPU memory used when the model is ready, 32K, no second block
PF_ROWS, STEPS, ATT_BLOCK = 32, 40, 64
DCB = KARGS = 4 * MIB
EXT_GUARD = 64 << 10    # engine_view.inc SPREAD_GUARD: the second block's last bytes stay unused
EXT_UNIT = 64 << 10     # ...and its tensors are chosen in units of this size (SPREAD_UNIT)
EXT_MIN = 1 << 20       # ...among those of at least this size (SPREAD_MIN)
ROW_BYTES = 2304        # an embedding row as the file has it (q4row: 2048 bytes of nibbles, 128 fp16 scales)
EXTRA_ROWS = 32768      # resident embedding rows on top of the draft's (rows_extra.bin)


def read_model():
    d = (ASSETS / "model.idx").read_bytes()
    v = struct.unpack("<10I", d[4:44])
    x = struct.unpack("<8I", d[192:224])
    weights_size, n = struct.unpack("<QI", d[180:192])
    s = dict(n_layers=v[0], hidden=v[1], inter=v[2], n_heads=v[3], n_kv=v[4], head_dim=v[5], vocab=v[6],
             n_kh=x[0], n_vh=x[1], dk=x[2], dv=x[3], rope_dim=x[4], full_mask=x[5], weights_size=weights_size)
    s["t"] = [struct.unpack("<QQIIQI", d[224 + i * 36:224 + (i + 1) * 36]) for i in range(n)]   # off size rows cols scales fmt
    m = (ASSETS / "mtp.idx").read_bytes()
    s["nd"] = struct.unpack("<I", m[4:8])[0]
    s["mtp_w"], s["mtp_t"] = struct.unpack("<QQ", m[136:152])
    return s


def a256(x):
    return (x + 255) & ~255


def spread_pick(sizes, room):
    """engine_view.inc spread_pick: the tensors that fill `room` bytes best (a subset sum in 64 KiB units over those of
    1 MiB or more, tried from the largest; the first tensor that reaches a sum keeps it). Returns their indices."""
    cap = (room - EXT_GUARD) // EXT_UNIT if room > EXT_GUARD else 0
    by = [-1] * (cap + 1)
    by[0] = len(sizes)   # (the empty sum)
    for i in sorted(range(len(sizes)), key=lambda k: -sizes[k]):   # (stable: equal ones in their order)
        w = (sizes[i] + EXT_UNIT - 1) // EXT_UNIT
        if sizes[i] < EXT_MIN or w > cap:
            continue
        for c in range(cap, w - 1, -1):   # (downwards: by[c - w] is of the tensors before this one)
            if by[c] < 0 and by[c - w] >= 0:
                by[c] = i
    c = max(k for k in range(cap + 1) if by[k] >= 0)
    out = []
    while c:
        i = by[c]
        out.append(i)
        c -= (sizes[i] + EXT_UNIT - 1) // EXT_UNIT
    return out


def engine(s, ctx, ext=0, kernels_blocks=None):
    """MiB per line item of the engine's block when the model is ready, in engine_init's order. ext: bytes of the second
    block (0: the weights in one piece, as without it). kernels_blocks: cache blocks the kernels' attention is laid out
    for (kernels.bin 4, kernels64.bin 8)."""
    H, F, hd = s["hidden"], s["inter"], s["head_dim"]
    nfull = bin(s["full_mask"]).count("1")
    ngdn = s["n_layers"] - nfull
    nblk = ctx // 8192
    kblocks = kernels_blocks or (8 if ctx > 32768 else 4)
    out = {}
    out["comandos, argumentos y código de los kernels"] = DCB + KARGS + (ASSETS / "kernels.bin").stat().st_size
    out["tabla de RoPE (una fila por posición)"] = ctx * s["rope_dim"] * 4
    kb = s["n_kv"] * 8192 * (hd // 2 + 4)
    S = a256(nfull * 2 * kb)
    lend = nfull * (4096 * s["n_kv"] * hd * 2 + 4096 * s["n_kv"] * (hd + 4))
    out[f"caché TurboQuant (bloques de 8192 posiciones, {S / MIB:.0f} MiB cada uno)"] = max(S + lend, nblk * S)
    conv_n = 2 * s["n_kh"] * s["dk"] + s["n_vh"] * s["dv"]
    state = s["n_vh"] * s["dk"] * s["dv"] * 4
    out["estado de las 24 capas DeltaNet"] = ngdn * (a256(conv_n * 12) + a256(state))
    part_seq = max(ctx, 8192 * kblocks)
    out["partes de la atención (un trozo por cada 64 posiciones y cabeza)"] = \
        s["n_heads"] * (part_seq // ATT_BLOCK) * (hd + 2) * 4
    rows_head = s["t"][-2][2]
    acts = 2 * H * 4 + max(s["n_heads"] * hd, s["n_vh"] * s["dv"]) * 4 + F * 4 + (max(F, H) // 32 * 4 + 4096)
    acts += max(2 * PF_ROWS, STEPS) * H * 4 + (2 * s["n_heads"] + 2 * s["n_kv"]) * hd * 4
    acts += (conv_n + s["n_vh"] * s["dv"] + 2 * s["n_vh"] + 64) * 4 + 2 * H * 4 + 2 * F * 4 + rows_head * 4
    mc = max(t[3] for t in s["t"] if t[5] in (6, 8))
    mr = max(t[2] for t in s["t"] if t[5] in (6, 8) and t[2] <= 12416)
    acts += PF_ROWS * mc * 4 + 2 * (PF_ROWS * mc // 32 * 4) + 16 * mr * 4 + 256 + 4096 * 4
    acts += 2 * PF_ROWS * H * 4 + PF_ROWS * 2 * F * 4 + PF_ROWS * F * 4
    out["activaciones y búferes del prompt"] = acts
    gpu = [(i, t[1]) for i, t in enumerate(s["t"]) if t[0] < s["weights_size"]]
    moved = []
    if ext:
        moved = [gpu[k] for k in spread_pick([sz for _, sz in gpu], ext)]
        out["pesos en el bloque del motor"] = sum(a256(sz) for _, sz in gpu) - sum(a256(sz) for _, sz in moved)
    else:
        out["pesos en el bloque del motor"] = s["weights_size"]   # (the GPU part of the file, in one piece)
    return {k: v / MIB for k, v in out.items()}, sum(sz for _, sz in moved) / MIB, len(moved)


def head_mib(s, ctx, table_inside):
    """The MTP head in T3's lent memory (engine_spec.inc spec_layout): weights, its table of draft rows (unless the
    engine keeps the table itself), its cache and its buffers."""
    H, hd = s["hidden"], s["head_dim"]
    nfull = bin(s["full_mask"]).count("1")
    ngdn = s["n_layers"] - nfull
    kb = s["n_kv"] * 8192 * (hd // 2 + 4)
    conv_n = 2 * s["n_kh"] * s["dk"] + s["n_vh"] * s["dv"]
    ld = next(t[2] for i, t in enumerate(s["t"]) if t[2] == 12416)
    R = PF_ROWS
    b = s["mtp_w"] + (s["mtp_t"] if table_inside else 0) + 2 * kb * max(2, ctx // 8192)
    b += R * H * 4 + (R + 1) * H * 4 + R * 2 * H * 4 + 3 * R * H * 4 + R * s["n_heads"] * hd * 4
    b += 3 * s["nd"] * 4 + 4 * s["t"][-2][2] * 4 + ngdn * 4 * conv_n * 4 + ngdn * 4 * ld * 4 + 8 * 4096 + 40000 * 4
    return b / MIB


def state_copy_mib(s):
    """One copy of the conversation's recurrent state (engine_state_size): the DeltaNet layers' state and the head's
    carry. The API's saved states and "Pensar"'s are this size."""
    nfull = bin(s["full_mask"]).count("1")
    conv_n = 2 * s["n_kh"] * s["dk"] + s["n_vh"] * s["dv"]
    return ((s["n_layers"] - nfull) * (a256(conv_n * 12) + a256(s["n_vh"] * s["dk"] * s["dv"] * 4)) + s["hidden"] * 4) / MIB


def f(x, signed=False):
    t = f"{abs(x):,.1f}".replace(",", " ")
    return (("+" if x >= 0 else "−") + t) if signed else t


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ext_mib = int(next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--ext=")), 512))
    s = read_model()
    b32, _, _ = engine(s, 32768)
    corr = MEASURED_32K - sum(b32.values())   # what the formulas miss of the measured figure (alignment, small buffers)
    print(f"Bloque del motor: {APP_TOTAL} − {KERNEL_FLEX} − {FLEX} − {FRAMEBUFFERS} − {SCREEN_POOL} − {DIALOG_MARGIN} − "
          f"{STEP_SLACK} = **{BLOCK} MiB**. Las fórmulas dan {sum(b32.values()):.1f} MiB para el 9B listo a 32K; "
          f"medido en la consola: {MEASURED_32K:.0f} (corrección {corr:+.1f}).\n")

    cols = [("32K, sin segundo bloque (hoy)", 32768, 0), (f"32K, con segundo bloque de {ext_mib}", 32768, ext_mib * MIB),
            (f"64K, con segundo bloque de {ext_mib}", 65536, ext_mib * MIB)]
    res = [engine(s, ctx, ext, 8 if ext else 4) for _, ctx, ext in cols]
    for (r, _, _), (_, _, ext) in zip(res, cols):   # what the engine adds when the second block is there
        if ext:
            r["tabla de filas de entrada (las del borrador y otras tantas)"] = (s["nd"] + EXTRA_ROWS) * ROW_BYTES / MIB
            r["segundo estado guardado de la API"] = state_copy_mib(s)
    keys = []
    for r, _, _ in res:
        for k in r:
            if k not in keys:
                keys.append(k)
    print("### El bloque del motor, partida por partida (MiB)\n")
    print("| Partida | " + " | ".join(c[0] for c in cols) + " |")
    print("|---|" + "---:|" * len(cols))
    for k in keys:
        print(f"| {k} | " + " | ".join(f(r[k]) if k in r else "—" for r, _, _ in res) + " |")
    tot = [sum(r.values()) + corr for r, _, _ in res]
    print("| **modelo listo** (con la corrección) | " + " | ".join(f"**{f(t)}**" for t in tot) + " |")
    print(f"| voz (T3) + trabajo del dictado | " + " | ".join(f(T3_MIB + DICT_MIB) for _ in cols) + " |")
    free = [BLOCK - t - T3_MIB - DICT_MIB for t in tot]
    print("| **libre en el bloque del motor** | " + " | ".join(f"**{f(x, True)}**" for x in free) + " |")
    print("| pesos en el segundo bloque | " + " | ".join(f"{f(m)} ({n} tensores)" if n else "—" for _, m, n in res) + " |")

    table = (s["nd"] + EXTRA_ROWS) * ROW_BYTES / MIB
    table_nd = s["nd"] * ROW_BYTES / MIB
    st = state_copy_mib(s)
    moved = res[2][1]
    d_cache = res[2][0][next(k for k in res[2][0] if k.startswith("caché"))] - b32[next(k for k in b32 if k.startswith("caché"))]
    d_part = res[2][0][next(k for k in res[2][0] if k.startswith("partes"))] - b32[next(k for k in b32 if k.startswith("partes"))]
    d_rope = res[2][0][next(k for k in res[2][0] if k.startswith("tabla"))] - b32[next(k for k in b32 if k.startswith("tabla"))]
    print(f"\n### Qué compran los {ext_mib} MiB del segundo bloque\n")
    print("| Partida | MiB |\n|---|---:|")
    rows = [(f"Pesos que pasan al segundo bloque (de {ext_mib}; cada tensor entero)", moved),
            ("Contexto de 32K a 64K: caché TurboQuant", -d_cache),
            ("Contexto de 32K a 64K: partes de la atención y tabla de RoPE", -(d_part + d_rope)),
            (f"Tabla de filas del borrador ({s['nd'] // 1024}K filas): sale de la memoria prestada de la voz", -table_nd),
            (f"Otras {EXTRA_ROWS // 1024}K filas de entrada en memoria", -(table - table_nd)),
            ("Segundo estado guardado de la API (fin de instrucciones y herramientas)", -st)]
    for name, v in rows:
        print(f"| {name} | {f(v, True)} |")
    left = moved - d_cache - d_part - d_rope - table - st
    print(f"| **Queda de margen** | **{f(left, True)}** |")
    print(f"| Libre hoy a 32K | {f(free[0], True)} |")
    print(f"| **Libre a 64K con todo lo anterior** | **{f(free[0] + left, True)}** |")
    h32, h64, h64t = head_mib(s, 32768, True), head_mib(s, 65536, False), head_mib(s, 65536, True)
    print(f"\nLa cabeza MTP vive en la memoria prestada de la voz ({T3_LENT:.0f} MiB): a 32K ocupa {h32:.0f}; a 64K "
          f"ocuparía {h64t:.0f} con su tabla dentro (no cabe) y ocupa {h64:.0f} con la tabla en el bloque del motor.")
    print(f"\nUna copia del estado de la conversación: {st:.1f} MiB. El trabajo del dictado ({DICT_MIB:.0f} MiB) guarda "
          f"una (la de «Pensar» y la de la API); el estado tras el prompt de sistema vive en el último bloque de 8192 "
          f"posiciones de la caché hasta que una conversación llega ahí.")
    print("\n### Sin dictado (no hecho; solo la cuenta)\n")
    print("| Qué liberaría | MiB |\n|---|---:|")
    print("| Memoria flexible (pesos del dictado; pasaría a ser memoria directa del motor) | 339 |")
    print(f"| Memoria de GPU (trabajo del dictado; la copia del estado necesitaría otro sitio: {st:.1f}) | ~70 |")


if __name__ == "__main__":
    main()
