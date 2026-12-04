"""The 27B's model.idx (pc/convert_27b.py) against what chat/engine.c load_index and engine_t27.inc expect of it: the
header, where each layer's tensors are (8 per full-attention layer, 11 per Gated DeltaNet layer, alpha | beta last),
their formats and shapes, lm_head and the records after it. Reads chat/assets_27b/model.idx (or the one given).

Run (from the repository's root): python tests/model27_idx_test.py [path/to/model.idx]
"""
import struct
import sys
from pathlib import Path

fails = checks = 0


def ok(cond, what):
    global fails, checks
    checks += 1
    if not cond:
        fails += 1
        print("FAIL:", what)


path = Path(sys.argv[1] if len(sys.argv) > 1 else "chat/assets_27b/model.idx")
d = path.read_bytes()
magic, n_layers, hidden, inter, n_heads, n_kv, head_dim, vocab, max_seq, eos, eos2 = struct.unpack_from("<4s10I", d)
eps, theta = struct.unpack_from("<2f", d, 44)
wpath = d[52:180].split(b"\0")[0].decode()
gpu_size, n_t = struct.unpack_from("<QI", d, 180)
x = struct.unpack_from("<16I", d, 192)
n_kh, n_vh, dk, dv, rope_dim = x[:5]
mask = x[5] | x[6] << 32
im_start, flags, had_block, head_res, n_groups, gdn_n = x[7:13]
kvb = (x[13] & 255 or 4, (x[13] >> 8) & 255 or 4)
win, wmask = x[14], x[15]   # sliding window: positions, and which full-attention layers (bit j: the j-th) take it
ok(magic == b"PMT5", "magic")
ext_at = 256 + 36 * n_t   # (flag 64: the extension's table after the records, convert_27b.py --ext)
n_e = struct.unpack_from("<I", d, ext_at + 4)[0] if flags & 64 and len(d) >= ext_at + 48 else 0
mtp_at = ext_at + (48 + 36 * n_e if flags & 64 else 0)   # (flag 128: the MTP head's table after the extension's)
n_m = struct.unpack_from("<I", d, mtp_at + 4)[0] if flags & 128 and len(d) >= mtp_at + 24 else 0
ok(len(d) == mtp_at + (24 + 36 * n_m if flags & 128 else 0), "length")
recs = [struct.unpack_from("<QQIIQI", d, 256 + 36 * i) for i in range(n_t)]   # off, size, rows, cols, scales, fmt
ok(flags & 7 == 7, "flags: untied lm_head, embedding rows on the disk, ids")
ok(gdn_n == 11 and had_block == 1024, "GDN tensors per layer, rotation block")
ok(kvb in ((4, 4), (3, 3), (2, 3)), f"cache bits {kvb}")
n_full_layers = bin(mask).count("1")
ok((win == 0 and wmask == 0) or (win >= 64 and win % 64 == 0 and 0 < wmask < 1 << n_full_layers),
   f"sliding window {win} on layers {wmask:#x}")
TERN = (9, 16, 17, 19, 20)   # t1 (the GGUF's blocks moved) or kernels-27b's tl4: t7, t13, t13 + 8- / 4-bit scales
ok(max_seq == 8192 and head_dim == 256 and n_heads // n_kv <= 6, "attention shape")
ok(eos == 248046 and eos2 == 248044 and im_start == 248045, "special tokens")
ok((head_res + n_groups) % 64 == 0, "lm_head rows: whole tiles")

ok(recs[0][5] == 10 and recs[0][2] >= vocab and recs[0][1] == recs[0][2] * hidden // 128 * 28, "embedding rows (fmt 10)")
ok(recs[0][0] >= gpu_size, "embedding past the GPU part")
ok(recs[1][5] == 0 and recs[1][2] == hidden, "final_norm")
conv_n = 2 * n_kh * dk + n_vh * dv
b = 2
for i in range(n_layers):
    full = mask >> i & 1
    ok(recs[b][2] == hidden and recs[b + 1][2] == hidden, f"layer {i}: norms")
    if full:
        ok(recs[b + 2][2] == head_dim and recs[b + 3][2] == head_dim, f"layer {i}: q / k norm")
        q = recs[b + 4]
        ok(q[5] in TERN and q[2] == (2 * n_heads + 2 * n_kv) * head_dim and q[3] == hidden, f"layer {i}: wqkv")
        o = recs[b + 5]
        ok(o[5] in TERN and o[2] == hidden and o[3] == n_heads * head_dim, f"layer {i}: wo")
        gu, dn = recs[b + 6], recs[b + 7]
        b += 8
    else:
        w = recs[b + 2]
        ok(w[5] in TERN and w[2] == 2 * n_kh * dk + 2 * n_vh * dv and w[3] == hidden, f"layer {i}: w_in")
        ok(recs[b + 3][2] == conv_n and recs[b + 3][3] == 4, f"layer {i}: conv")
        ok(recs[b + 4][2] == n_vh and recs[b + 5][2] == n_vh and recs[b + 6][2] == dv, f"layer {i}: A, dt, gnorm")
        wo = recs[b + 7]
        ok(wo[5] in TERN and wo[2] == hidden and wo[3] == n_vh * dv, f"layer {i}: wout")
        gu, dn = recs[b + 8], recs[b + 9]
        ba = recs[b + 10]
        ok(ba[5] in (13, 14) and ba[2] == 2 * n_vh and ba[3] == hidden, f"layer {i}: w_ba")
        b += 11
    ok(gu[5] in TERN and gu[2] == 2 * inter and gu[3] == hidden, f"layer {i}: wgu")
    ok(dn[5] in TERN and dn[2] == hidden and dn[3] == inter, f"layer {i}: wdown")
head = recs[b]
packs = flags & 32   # (lm_head's slot: a chat pack and a code pack on the disk, before the ids)
n_after = 8 if packs else 5
ok(b == n_t - 1 - n_after, f"lm_head right before the {n_after} records after it")
ok(head[5] in TERN and head[2] == head_res + n_groups and head[3] == hidden, "lm_head")
sg, mg, rare, grp = recs[b + 1:b + 5]
ids = recs[n_t - 1]
if packs:
    pc, pk, cid = recs[b + 5:b + 8]
    r0, R = pc[4], pc[2]
    ok(pc[5] == 21 and pk[5] == 21 and pc[2] == pk[2] == cid[2] and pc[1] == pk[1] and pc[3] == pk[3] == hidden,
       "the two packs: same rows and bytes")
    ok(r0 == pk[4] and r0 % 64 == 0 and r0 + R == head[2] and R % 64 == 0, "the packs: the slot's rows from a tile on")
    ok(pc[0] >= gpu_size and pk[0] >= gpu_size and cid[0] >= gpu_size, "the packs on the disk")
    ok(cid[5] == 7 and cid[1] == R * 4, "the code pack's ids")
    ok(pc[1] == R // 64 * (head[4] // (head[2] // 64)) + R // 64 * (hidden // 256 * 64) + R * 4,
       "a pack's bytes: its tiles' codes and 4-bit scales, its rows' floats")
widths = [(sg[4] >> (16 * k)) & 0xFFFF for k in range(sg[2])]
ok(sg[5] == 15 and sum(widths) == sg[3] and hidden in widths and inter in widths, "signs")
ok(mg[5] == 0 and mg[2] == n_groups, "probe margins")
ok(rare[5] == 11 and rare[2] == vocab - head_res and rare[0] >= gpu_size, "rare rows on the disk")
ok(grp[5] == 12 and grp[2] == n_groups + 1, "groups")
ok(ids[5] == 7 and ids[2] == vocab, "ids")
gpu = [r for r in recs if r[0] < gpu_size]
ok(all(r[0] % 256 == 0 and r[0] + r[1] <= gpu_size for r in gpu), "GPU part aligned and inside")
spans = sorted((r[0], r[0] + r[1]) for r in recs)
ok(all(a[1] <= c[0] for a, c in zip(spans, spans[1:])), "no overlap")
ok(all(r[5] not in TERN or (r[2] % 64 == 0 and r[3] % 1024 == 0 and r[3] in widths) for r in recs), "ternary shapes")
ext_note = ""
if flags & 64:   # the extension: the left-out Gated DeltaNet layers (11 records each, as in the core) and lm_head whole
    magic_e, _, n_add, rows_all, *rest = struct.unpack_from("<4s3I4IQQ", d, ext_at)
    added, e_off, e_size = rest[:n_add], rest[4], rest[5]
    erecs = [struct.unpack_from("<QQIIQI", d, ext_at + 48 + 36 * k) for k in range(n_e)]
    ok(magic_e == b"PEXT" and 1 <= n_add <= 4 and n_e == 11 * n_add + 1, "extension: its table")
    ok(all(a % 4 != 3 for a in added) and list(added) == sorted(added) and len(added) + n_layers <= 64,
       "extension: Gated DeltaNet layers, in order")
    ok(e_off % 4096 == 0 and e_off >= max(r[0] + r[1] for r in recs), "extension: after the whole file")
    ok(all(e_off <= r[0] and r[0] + r[1] <= e_off + e_size for r in erecs), "extension: its records inside it")
    for k in range(n_add):
        er = erecs[11 * k:11 * k + 11]
        ok(er[2][5] in TERN and er[2][2] == 2 * n_kh * dk + 2 * n_vh * dv and er[7][2] == hidden and
           er[8][2] == 2 * inter and er[9][3] == inter and er[10][5] in (13, 14), f"extension: layer {added[k]}")
    ha = erecs[-1]
    ok(ha[5] == head[5] and ha[3] == hidden and ha[2] % 64 == 0 and rows_all == vocab and ha[2] >= rows_all,
       "extension: lm_head whole (the ids record's rows)")
    ext_note = f"; extension: layers {list(added)}, lm_head {rows_all} rows, {e_size / 2**20:.1f} MiB from {e_off}"
if flags & 128:   # the MTP head: 13 records (chat/engine_spec27.inc), right after the extension in the file
    magic_m, _, m_off, m_size = struct.unpack_from("<4sIQQ", d, mtp_at)
    mrecs = [struct.unpack_from("<QQIIQI", d, mtp_at + 24 + 36 * k) for k in range(n_m)]
    ok(magic_m == b"PMTP" and n_m == 13 and flags & 64 and m_off == e_off + e_size and m_off % 4096 == 0,
       "MTP head: its table, after the extension")
    ok(all(m_off <= r[0] and r[0] + r[1] <= m_off + m_size and r[0] % 256 == 0 for r in mrecs), "MTP head: records inside")
    shapes = [(r[2], r[3]) for r in mrecs]
    qkv = (2 * n_heads + 2 * n_kv) * head_dim
    ok(shapes == [(hidden, 1), (hidden, 1), (hidden, hidden), (hidden, hidden), (hidden, 1), (hidden, 1), (head_dim, 1),
                  (head_dim, 1), (qkv, hidden), (hidden, n_heads * head_dim), (2 * inter, hidden), (hidden, inter),
                  (hidden, 1)], "MTP head: pre_e, pre_h, fc_e, fc_h, norms, wqkv, wo, wgu, wdown, norm")
    ok(all(r[5] == head[5] for r in mrecs if r[3] > 1) and all(r[5] == 0 for r in mrecs if r[3] == 1),
       "MTP head: its matrices in lm_head's format, its norms f32")
    ext_note += f"; MTP head {m_size / 2**20:.1f} MiB from {m_off}"
print(f"{path}: {n_layers} layers, GPU part {gpu_size / 2**20:.1f} MiB, lm_head {head_res} + {n_groups} probes, "
      f"{wpath}{ext_note}")
print(f"{checks} checks, {fails} failed")
sys.exit(1 if fails else 0)
