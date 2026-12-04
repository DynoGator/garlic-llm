// The 27B's two views of its weights file, and its weights in one or two blocks of GPU memory. Included by engine.c,
// and by tests/ext_load_test.c and tests/engine_t27_test.c with stubs for what engine.c gives it (fail, say).
//  - The file's core, what model.idx's records describe, is the model as it runs in the engine's block alone: R1
//    leaves a layer out (14) and keeps lm_head's slot (pc/convert_27b.py --drop, --slots). Its extension (--ext:
//    model.idx flag 64 and a "PEXT" table after the records) holds the left-out layers and lm_head whole, in the ids
//    record's order (the resident rows, then the rare ones).
//  - t27_view switches between them: the layers (n_layers, full_mask, layer_base), lm_head (head_idx, head_res), the
//    packs and the window's layers. The extension's records lie in t[] past the core's (n_tensors stays the core's).
//  - With a second block of GPU memory (ext_mem.h) the engine tries the whole model first: t27_layout_first and
//    t27_layout_next give the layouts in order (the whole model at 32K, at 16K without the window, at 16K with it,
//    then the core as without the block).
//  - The core is read as before, the file's GPU part in one piece. The whole model's tensors are placed one by one,
//    each whole in the engine's block or the second one (only weights go there: gpu_blocks.h), and read from the file
//    in its order (engine_place, engine_read_weights).
//  - The 9B with a second block (e->spread) has no views: its file's GPU part, tensor by tensor, with those that fill
//    the second block best there (spread_pick) and the rest in the engine's block, read in the file's order as well.

#include "gpu_blocks.h"

// The 9B's weights over two blocks: which tensors go to the second one. Among those of SPREAD_MIN bytes or more, the
// set whose sizes, in units of SPREAD_UNIT, come closest to the block's room less SPREAD_GUARD (a subset sum; the
// tensors are tried from the largest, so the set is made of few large ones). The guard stays unused at the block's
// end: a product kernel may read a few words past a matrix. want[i] = 2 for the chosen ones, 1 for the others (the
// engine's block: gpu_place). Returns how many were chosen; 0 also when there is no room or no memory.
#define SPREAD_UNIT (64u << 10)
#define SPREAD_MIN (1u << 20)
#define SPREAD_GUARD (64u << 10)
static __attribute__((unused)) uint32_t spread_pick(const uint64_t* size, uint32_t n, uint64_t room, uint8_t* want) {
    for (uint32_t i = 0; i < n; i++) want[i] = 1;
    if (room <= SPREAD_GUARD || n > 65534) return 0;
    uint32_t cap = (uint32_t)((room - SPREAD_GUARD) / SPREAD_UNIT), top = 0, picked = 0;
    uint16_t* by = malloc(((size_t)cap + 1) * 2);      // by[c]: the tensor that first made the sum c (0xFFFF: none)
    uint32_t* order = malloc((size_t)(n ? n : 1) * 4);
    if (!by || !order || !cap) {
        free(by), free(order);
        return 0;
    }
    for (uint32_t i = 0; i < n; i++) {   // the largest first (equal ones in their order)
        uint32_t j = i;
        for (; j > 0 && size[order[j - 1]] < size[i]; j--) order[j] = order[j - 1];
        order[j] = i;
    }
    memset(by, 0xFF, ((size_t)cap + 1) * 2);
    by[0] = 0xFFFE;   // (the empty sum)
    for (uint32_t k = 0; k < n; k++) {
        uint32_t i = order[k];
        uint64_t w = (size[i] + SPREAD_UNIT - 1) / SPREAD_UNIT;
        if (size[i] < SPREAD_MIN || w > cap) continue;
        for (uint32_t c = cap; c >= (uint32_t)w; c--)   // (downwards: by[c - w] is of the tensors before this one)
            if (by[c] == 0xFFFF && by[c - w] != 0xFFFF) by[c] = (uint16_t)i;
    }
    for (uint32_t c = cap; c > 0; c--)
        if (by[c] != 0xFFFF) {
            top = c;
            break;
        }
    for (uint32_t c = top; c > 0;) {
        uint32_t i = by[c];
        want[i] = 2, picked++;
        c -= (uint32_t)((size[i] + SPREAD_UNIT - 1) / SPREAD_UNIT);
    }
    free(by), free(order);
    return picked;
}

// Layers of the window (model.idx x[15]: bit j for the j-th full-attention layer) in the layers' numbering
static uint64_t t27_window_layers(uint64_t full_mask, uint32_t n_layers, uint32_t wmask) {
    uint64_t out = 0;
    for (uint32_t i = 0, j = 0; i < n_layers && i < 64; i++)
        if (full_mask >> i & 1) {
            if (j < 32 && (wmask >> j & 1)) out |= 1ull << i;
            j++;
        }
    return out;
}

// The extension's records in model.idx's bytes d (size of them) at `at`, right after the core's: how many (0 if there
// is no table there)
static __attribute__((unused)) uint32_t t27_ext_count(const uint8_t* d, size_t size, size_t at) {
    uint32_t n;
    if (at + 48 > size || memcmp(d + at, "PEXT", 4)) return 0;
    memcpy(&n, d + at + 4, 4);
    return n <= 4 * 16 + 1 && at + 48 + (size_t)n * 36 <= size ? n : 0;
}

// "<4s3I4IQQ": PEXT, records, layers, lm_head whole's rows in use, the layers (the whole model's numbering), offset
// and size of the extension in the weights file; then its records ("<QQIIQI", as the core's) into t[n_tensors..],
// which has room for them. The core's view (e->core) must be set. 0, or -1 with e->error.
static __attribute__((unused)) int t27_ext_read(Engine* e, const uint8_t* d, size_t size, size_t at) {
    uint32_t h[7], n = t27_ext_count(d, size, at);
    if (!n) {
        fail(e, "model.idx: flag 64 but no extension table");
        return -1;
    }
    memcpy(h, d + at + 4, sizeof(h));
    memcpy(&e->ext_off, d + at + 32, 8);
    memcpy(&e->ext_size, d + at + 40, 8);
    e->ext_recs = h[0], e->ext_n_layers = h[1], e->ext_head_rows = h[2];
    int ok = h[1] >= 1 && h[1] <= 4 && h[0] == h[1] * e->gdn_n + 1;   // (only Gated DeltaNet layers are left out)
    for (uint32_t k = 0; ok && k < h[1]; k++) {
        e->ext_layer[k] = h[3 + k];
        ok = e->ext_layer[k] < e->core.n_layers + h[1] && (!k || e->ext_layer[k] > e->ext_layer[k - 1]);
    }
    for (uint32_t i = 0; ok && i < n; i++) {
        Tensor* t = &e->t[e->n_tensors + i];
        const uint8_t* r = d + at + 48 + (size_t)i * 36;
        memset(t, 0, sizeof(*t));
        memcpy(&t->off, r, 8), memcpy(&t->size, r + 8, 8), memcpy(&t->rows, r + 16, 4), memcpy(&t->cols, r + 20, 4);
        memcpy(&t->scales, r + 24, 8), memcpy(&t->fmt, r + 32, 4);
        ok = t->off >= e->ext_off && t->size <= e->ext_size && t->off - e->ext_off <= e->ext_size - t->size;
    }
    const Tensor* hd = &e->t[e->n_tensors + n - 1];
    const Tensor* ch = &e->t[e->core.head_idx];
    if (!ok || hd->fmt != ch->fmt || hd->cols != ch->cols || hd->rows % 64 || hd->rows < e->ext_head_rows ||
        e->ext_head_rows < ch->rows - e->core.n_groups) {
        e->ext_recs = 0;
        fail(e, "model.idx: the extension's table does not match the core");
        return -1;
    }
    return 0;
}

// The MTP head's table in model.idx's bytes at `at` (after the extension's): "<4sIQQ" PMTP, records, offset and size of
// its section in the weights file; how many records (0 if there is no table there, at most 16)
static __attribute__((unused)) uint32_t t27_mtp_count(const uint8_t* d, size_t size, size_t at) {
    uint32_t n;
    if (at + 24 > size || memcmp(d + at, "PMTP", 4)) return 0;
    memcpy(&n, d + at + 4, 4);
    return n <= 16 && at + 24 + (size_t)n * 36 <= size ? n : 0;
}

// Its records ("<QQIIQI") into t[n_tensors + ext_recs ..], which has room for them. 0, or -1 with e->error.
static __attribute__((unused)) int t27_mtp_read(Engine* e, const uint8_t* d, size_t size, size_t at) {
    uint32_t n = t27_mtp_count(d, size, at);
    if (!n) {
        fail(e, "model.idx: flag 128 but no MTP table");
        return -1;
    }
    memcpy(&e->mtp_off, d + at + 8, 8);
    memcpy(&e->mtp_size, d + at + 16, 8);
    int ok = 1;
    for (uint32_t i = 0; ok && i < n; i++) {
        Tensor* t = &e->t[e->n_tensors + e->ext_recs + i];
        const uint8_t* r = d + at + 24 + (size_t)i * 36;
        memset(t, 0, sizeof(*t));
        memcpy(&t->off, r, 8), memcpy(&t->size, r + 8, 8), memcpy(&t->rows, r + 16, 4), memcpy(&t->cols, r + 20, 4);
        memcpy(&t->scales, r + 24, 8), memcpy(&t->fmt, r + 32, 4);
        ok = t->off >= e->mtp_off && t->size <= e->mtp_size && t->off - e->mtp_off <= e->mtp_size - t->size;
    }
    if (!ok) {
        fail(e, "model.idx: the MTP head's records are outside its section");
        return -1;
    }
    e->mtp_recs = n;
    return 0;
}

// The core's view (whole 0) or the whole model's (1, with an extension); the window's layers for e->win (0: none)
static void t27_view(Engine* e, int whole) {
    whole = whole && e->ext_recs && e->whole_base;
    if (!whole) {
        e->n_layers = e->core.n_layers, e->full_mask = e->core.full_mask, e->layer_base = e->core.layer_base;
        e->head_idx = e->core.head_idx, e->head_res = e->core.head_res, e->n_groups = e->core.n_groups;
        e->packs = e->core.packs;
    } else {
        uint32_t n = e->core.n_layers + e->ext_n_layers, c = 0, k = 0, x = e->n_tensors;
        uint64_t mask = 0;
        for (uint32_t i = 0; i < n; i++)
            if (k < e->ext_n_layers && e->ext_layer[k] == i) {   // (a Gated DeltaNet layer: gdn_n records)
                e->whole_base[i] = x;
                x += e->gdn_n, k++;
            } else {
                e->whole_base[i] = e->core.layer_base[c];
                mask |= (e->core.full_mask >> c & 1) << i;
                c++;
            }
        e->n_layers = n, e->full_mask = mask, e->layer_base = e->whole_base;
        e->head_idx = x, e->head_res = e->ext_head_rows, e->n_groups = 0, e->packs = 0;
    }
    e->whole = whole;
    e->win_layers = e->win ? t27_window_layers(e->full_mask, e->n_layers, e->win_fa) : 0;
    e->win_ring = e->win ? e->win + 64 : 0;
}

// Whether the file at path reaches `end` bytes (a section appended to it is there)
static __attribute__((unused)) int t27_file_has(const char* path, uint64_t end) {
#ifdef _WIN32
    int f = open(path, O_RDONLY | O_BINARY);
    long long have = f >= 0 ? _lseeki64(f, 0, SEEK_END) : -1;
#else
    int f = open(path, O_RDONLY);
    long long have = f >= 0 ? (long long)lseek(f, 0, SEEK_END) : -1;
#endif
    if (f >= 0) close(f);
    return have >= 0 && (uint64_t)have >= end;
}

// Whether the weights file holds the extension model.idx describes (it is appended to the file of before: a file not
// yet extended has the core alone)
static __attribute__((unused)) int t27_ext_present(const Engine* e) {
    return e->ext_recs && t27_file_has(e->weights_path, e->ext_off + e->ext_size);
}

// The same for the MTP head's section (appended after the extension)
static __attribute__((unused)) int t27_mtp_present(const Engine* e) {
    return e->mtp_recs && t27_file_has(e->weights_path, e->mtp_off + e->mtp_size);
}

// From model.idx's bytes alone, before there is an Engine (engine.c engine_ext_ready): where the extension ends in the
// weights file, and the file's path as the index names it (path: 129 bytes). 0 when it is not a 27B index with the
// extension's table.
static __attribute__((unused)) uint64_t t27_idx_ext_end(const uint8_t* d, size_t size, char* path) {
    uint32_t n_tensors, flags;
    uint64_t off, len;
    if (size < 256 || memcmp(d, "PMT5", 4)) return 0;
    memcpy(&n_tensors, d + 188, 4);
    memcpy(&flags, d + 192 + 8 * 4, 4);
    uint64_t at = 256 + (uint64_t)n_tensors * 36;
    if (!(flags >> 6 & 1) || at > size || !t27_ext_count(d, size, (size_t)at)) return 0;
    memcpy(&off, d + at + 32, 8);
    memcpy(&len, d + at + 40, 8);
    memcpy(path, d + 52, 128);
    path[128] = 0;
    return off + len;
}

// The first layout to try (max_seq: the context the kernels and the settings allow): with a second block (and the
// extension in the file: engine.c asks t27_ext_present first), the whole model; at 32K with the window, or at 16K
// without it. Else the core, as without the block.
static __attribute__((unused)) void t27_layout_first(Engine* e, int has_blk2, uint32_t max_seq) {
    int whole = has_blk2 && e->ext_recs;
    e->max_seq = whole && max_seq > 2 * 8192 ? max_seq : whole && max_seq > 8192 ? 2 * 8192 : max_seq;
    e->win = whole && e->max_seq <= 2 * 8192 ? 0 : e->win_idx;
    t27_view(e, whole);
}

// The next layout when this one does not fit: the whole model at 16K without the window, then with it; then the core
// at 16K (as without the block), then (any) 16K for 32K and 8K for 16K. 0: none left.
static __attribute__((unused)) int t27_layout_next(Engine* e) {
    if (e->whole && e->max_seq > 2 * 8192) {
        e->max_seq = 2 * 8192, e->win = 0;
        t27_view(e, 1);
        return 1;
    }
    if (e->whole && !e->win && e->win_idx) {
        e->win = e->win_idx;
        t27_view(e, 1);
        return 1;
    }
    if (e->whole) {
        e->win = e->win_idx;
        t27_view(e, 0);
        return 1;
    }
    if (e->max_seq > 2 * 8192) {
        e->max_seq = 2 * 8192;
        return 1;
    }
    if (e->max_seq > 8192) {
        e->max_seq = 8192;
        return 1;
    }
    return 0;
}

// The tensors the view reads into GPU memory: the core's GPU part, without lm_head's slot for the whole model, which
// takes the extension's records instead, and the MTP head's when the engine uses it (mtp_use). Their indices in list
// (room for n_tensors + ext_recs + mtp_recs); how many.
static uint32_t t27_gpu_list(const Engine* e, uint32_t* list) {
    uint32_t n = 0;
    for (uint32_t i = 0; i < e->n_tensors; i++)
        if (e->t[i].off < e->weights_size && !(e->whole && i == e->core.head_idx)) list[n++] = i;
    for (uint32_t i = 0; e->whole && i < e->ext_recs; i++) list[n++] = e->n_tensors + i;
    for (uint32_t i = 0; e->whole && e->mtp_use && i < e->mtp_recs; i++) list[n++] = e->n_tensors + e->ext_recs + i;
    return n;
}

// The tensors read into GPU memory tensor by tensor: the 27B's whole view, or the 9B's file over two blocks (spread)
static uint32_t view_gpu_list(const Engine* e, uint32_t* list) {
    if (!e->spread) return t27_gpu_list(e, list);
    uint32_t n = 0;
    for (uint32_t i = 0; i < e->n_tensors; i++)
        if (e->t[i].off < e->weights_size) list[n++] = i;
    return n;
}

// Where every tensor of the view lies (t[i].gpu): the core, the file's GPU part in one piece from e->next, as before;
// the whole model, each tensor in the engine's block (from e->next) or the second one (e->blk2), wherever it leaves
// the least room; the 9B's spread, those spread_pick names in the second block and the rest in the engine's. 0, or
// -1 when they do not fit (nothing taken then).
static __attribute__((unused)) int engine_place(Engine* e) {
    for (uint32_t i = 0; i < e->n_tensors + e->ext_recs + e->mtp_recs; i++) e->t[i].gpu = 0;
    e->mtp_use = 0;   // (the head is placed after the model, if there is room: engine_place_head)
    e->spread_n = 0;
    if (!e->whole && !e->spread) {
        uint64_t off = (e->next + 255) & ~255ull;
        if (off > e->mem_size || e->weights_size > e->mem_size - off) return -1;
        e->next = off + e->weights_size;
        e->model = (uint64_t)(uintptr_t)(e->mem + off);
        for (uint32_t i = 0; i < e->n_tensors; i++)
            if (e->t[i].off < e->weights_size) e->t[i].gpu = e->model + e->t[i].off;
        return 0;
    }
    uint32_t m = e->n_tensors + e->ext_recs + e->mtp_recs, *list = malloc(m * sizeof(uint32_t));
    uint64_t *size = malloc(m * 8), *addr = malloc(m * 8);
    uint8_t* want = e->spread ? malloc(m) : NULL;
    int r = -1;
    if (list && size && addr && (want || !e->spread)) {
        uint32_t n = view_gpu_list(e, list), picked = 0;
        for (uint32_t k = 0; k < n; k++) size[k] = e->t[list[k]].size;
        GpuBlock b[2] = {{e->mem, e->mem_size, e->next}, {e->blk2, e->blk2_size, 0}};
        if (e->spread) picked = spread_pick(size, n, gpu_block_room(&b[1]), want);
        r = gpu_place(b, 2, size, want, addr, (int)n);
        if (!r) {
            e->spread_n = picked;
            e->model = 0;
            for (uint32_t k = 0; k < n; k++) {
                e->t[list[k]].gpu = addr[k];
                if (!e->model || addr[k] < e->model) e->model = addr[k];
            }
            e->next = b[0].next, e->blk2_next = b[1].next;
        }
    }
    free(list), free(size), free(addr), free(want);
    return r;
}

// The MTP head's tensors, each whole in the room the two blocks have left after the model. 0, or -1 (nothing taken).
static __attribute__((unused)) int engine_place_head(Engine* e) {
    uint64_t size[16], addr[16];
    uint32_t t0 = e->n_tensors + e->ext_recs, n = e->mtp_recs;
    if (!n || n > 16) return -1;
    for (uint32_t k = 0; k < n; k++) size[k] = e->t[t0 + k].size;
    GpuBlock b[2] = {{e->mem, e->mem_size, e->next}, {e->blk2, e->blk2_size, e->blk2_next}};
    if (gpu_place(b, 2, size, NULL, addr, (int)n)) return -1;
    for (uint32_t k = 0; k < n; k++) e->t[t0 + k].gpu = addr[k];
    e->next = b[0].next, e->blk2_next = b[1].next;
    return 0;
}

static long long view_pread(int fd, void* buf, uint64_t n, uint64_t off) {
#ifdef _WIN32
    if (_lseeki64(fd, (long long)off, SEEK_SET) < 0) return -1;
    long long done = 0;
    while ((uint64_t)done < n) {   // (_read takes at most 2 GB at a time)
        int r = _read(fd, (uint8_t*)buf + done, (unsigned)(n - done < (1u << 30) ? n - done : (1u << 30)));
        if (r <= 0) break;
        done += r;
    }
    return done;
#else
    return pread(fd, buf, n, (off_t)off);
#endif
}

// The view's weights from the file into place (engine_place first): the core's GPU part in one read; the whole model
// tensor by tensor in the file's order, 32 MiB at a time. 0, or -1 with e->error.
static __attribute__((unused)) int engine_read_weights(Engine* e, ProgressFn progress, void* user) {
#ifdef _WIN32
    int f = open(e->weights_path, O_RDONLY | O_BINARY);
#else
    int f = open(e->weights_path, O_RDONLY);
#endif
    if (f < 0) {
        fail(e, "cannot open %s", e->weights_path);
        return -1;
    }
    uint32_t m = e->n_tensors + e->ext_recs + e->mtp_recs, n = 0, *list = malloc(m * sizeof(uint32_t));
    uint64_t total = 0, done = 0;
    int ok = list != NULL;
    if (ok && !e->whole && !e->spread) {   // (one piece: the file's first weights_size bytes)
        list[0] = UINT32_MAX, n = 1, total = e->weights_size;
    } else if (ok) {
        n = view_gpu_list(e, list);
        for (uint32_t a = 1; a < n; a++)   // (in the file's order: one pass over it)
            for (uint32_t b = a; b > 0 && e->t[list[b - 1]].off > e->t[list[b]].off; b--) {
                uint32_t x = list[b];
                list[b] = list[b - 1], list[b - 1] = x;
            }
        for (uint32_t k = 0; k < n; k++) total += e->t[list[k]].size;
    }
    uint64_t shown = total + e->read_more;   // (what start-up reads after this is part of the same bar)
    for (uint32_t k = 0; ok && k < n; k++) {
        const Tensor* t = list[k] == UINT32_MAX ? NULL : &e->t[list[k]];
        uint8_t* dst = (uint8_t*)(uintptr_t)(t ? t->gpu : e->model);
        uint64_t off = t ? t->off : 0, size = t ? t->size : e->weights_size;
        for (uint64_t d = 0; ok && d < size;) {
            uint64_t c = size - d < (32ull << 20) ? size - d : (32ull << 20);
            ok = dst && view_pread(f, dst + d, c, off + d) == (long long)c;
            if (!ok) break;   // (a chunk that was not read is not counted, nor shown as progress)
            d += c, done += c;
            if (progress) progress(user, (float)done / (float)shown, "Cargando el modelo");
        }
    }
    close(f);
    free(list);
    if (!ok) {
        fail(e, "weights file incomplete (%llu of %llu bytes read)", (unsigned long long)done, (unsigned long long)total);
        return -1;
    }
    return 0;
}
