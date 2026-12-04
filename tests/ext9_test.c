// Host test of the 9B with a second block of GPU memory: its weights over two blocks (chat/engine_view.inc
// spread_pick, engine_place, engine_read_weights) and its resident embedding rows (chat/engine_rows.inc), included as
// engine.c includes them.
//
//   ext9_test ASSETS SCRATCH     (ASSETS: chat/assets_9b; SCRATCH: a folder for the synthetic files)
//  - spread_pick against an exhaustive search on small sets: the sum it reaches is the best there is;
//  - the real model.idx (without its weights): for a second block of 0 to 512 MiB, which tensors go there, that each
//    lies whole in one block and none overlaps, that only weights of 1 MiB or more go to the second block and its
//    last 64 KiB stay unused; and the layouts engine_init tries (64K, 32K, 16K) with the engine's block of a base PS4
//    and the buffers of pc/budget_9b.py: 64K with 512 MiB, with the rows' table and the API's second state; without
//    the block, the model in one piece at 32K as before;
//  - a synthetic weights file read in one piece and over two blocks: the same bytes for every tensor, the bar's
//    fractions, a file cut short;
//  - the rows: the table's shape from the real assets, and with synthetic ones every extra row read from the
//    embedding as the file has it, the slots before and after the draft rows are read, lists that are not valid.
// Build: zig cc -std=gnu99 -Wall -Wextra -g -O1 -I chat tests/ext9_test.c -o build/ext9_test.exe
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif
#ifndef O_BINARY
#define O_BINARY 0
#endif

#include "engine.h"

static int fails, checks;
#define CHECK(c)                                                                \
    do {                                                                        \
        checks++;                                                               \
        if (!(c)) fails++, printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
    } while (0)
static int said;
static __attribute__((unused)) void say(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    printf("  (engine) ");
    vprintf(fmt, ap);
    printf("\n");
    va_end(ap);
    said++;
}
static void fail(Engine* e, const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(e->error, sizeof(e->error), fmt, ap);
    va_end(ap);
}
static uint8_t* read_file(const char* path, size_t* n) {
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t* d = malloc((size_t)sz + 1);
    if (d && fread(d, 1, (size_t)sz, f) != (size_t)sz) free(d), d = NULL;
    fclose(f);
    *n = (size_t)sz;
    return d;
}

#include "engine_view.inc"
#include "engine_rows.inc"

static uint32_t rnd_state = 12345;
static uint32_t rnd(void) {
    rnd_state = rnd_state * 1664525u + 1013904223u;
    return rnd_state >> 8;
}

#define MIBF 1048576.0

// ---- spread_pick against an exhaustive search --------------------------------------------------------------------
static void pick_cases(void) {
    for (int it = 0; it < 200; it++) {
        uint32_t n = 3 + rnd() % 12;
        uint64_t size[16], room = ((uint64_t)(4 + rnd() % 40) << 20) + rnd() % 70000;
        uint8_t want[16];
        for (uint32_t i = 0; i < n; i++)
            size[i] = rnd() % 5 == 0 ? rnd() % 900000 : (1u << 20) + (uint64_t)(rnd() % (9u << 20));
        uint32_t cap = (uint32_t)((room - SPREAD_GUARD) / SPREAD_UNIT), best = 0;
        for (uint32_t m = 0; m < 1u << n; m++) {   // every set of the tensors that may go
            uint32_t u = 0, ok = 1;
            for (uint32_t i = 0; i < n; i++)
                if (m >> i & 1) {
                    ok &= size[i] >= SPREAD_MIN;
                    u += (uint32_t)((size[i] + SPREAD_UNIT - 1) / SPREAD_UNIT);
                }
            if (ok && u <= cap && u > best) best = u;
        }
        uint32_t picked = spread_pick(size, n, room, want), got = 0, cnt = 0, small = 0;
        uint64_t bytes = 0;
        for (uint32_t i = 0; i < n; i++)
            if (want[i] == 2) {
                got += (uint32_t)((size[i] + SPREAD_UNIT - 1) / SPREAD_UNIT), cnt++, bytes += (size[i] + 255) & ~255ull;
                small += size[i] < SPREAD_MIN;
            } else
                CHECK(want[i] == 1);
        CHECK(got == best && cnt == picked && !small);
        CHECK(bytes + SPREAD_GUARD <= room);   // (they fit, 256-byte steps and all, and the guard stays)
    }
    uint64_t one[2] = {5u << 20, 3u << 20};
    uint8_t w[2];
    CHECK(spread_pick(one, 2, 0, w) == 0 && w[0] == 1 && w[1] == 1);              // no block
    CHECK(spread_pick(one, 2, SPREAD_GUARD, w) == 0 && w[0] == 1 && w[1] == 1);   // only the guard
    CHECK(spread_pick(one, 2, 2u << 20, w) == 0);                                 // nothing fits
    CHECK(spread_pick(one, 2, (8u << 20) + SPREAD_GUARD, w) == 2 && w[0] == 2 && w[1] == 2);
    CHECK(spread_pick(one, 2, (8u << 20) + SPREAD_GUARD - 1, w) == 1 && w[0] == 2 && w[1] == 1);   // the largest
    printf("spread_pick: the best sum on 200 random sets, and the edges\n");
}

// ---- the real model.idx ------------------------------------------------------------------------------------------
static int read_idx9(Engine* e, const char* dir) {
    char p[600];
    size_t size;
    snprintf(p, sizeof(p), "%s/model.idx", dir);
    uint8_t* d = read_file(p, &size);
    if (!d || size < 224 || memcmp(d, "PMQ5", 4)) return -1;
    uint32_t v[10], x[8];
    memcpy(v, d + 4, 40);
    memcpy(x, d + 192, 32);
    e->n_layers = v[0], e->hidden = v[1], e->vocab = v[6];
    memcpy(&e->weights_size, d + 180, 8);
    memcpy(&e->n_tensors, d + 188, 4);
    e->full_mask = x[5];
    if (224 + (size_t)e->n_tensors * 36 > size) return -1;
    e->t = calloc(e->n_tensors, sizeof(Tensor));
    for (uint32_t i = 0; i < e->n_tensors; i++) {
        const uint8_t* r = d + 224 + (size_t)i * 36;
        memcpy(&e->t[i].off, r, 8), memcpy(&e->t[i].size, r + 8, 8), memcpy(&e->t[i].rows, r + 16, 4);
        memcpy(&e->t[i].cols, r + 20, 4), memcpy(&e->t[i].scales, r + 24, 8), memcpy(&e->t[i].fmt, r + 32, 4);
    }
    e->head_idx = e->n_tensors - 2;   // (lm_head, then the ids)
    free(d);
    return 0;
}

// Every GPU tensor whole in one block, none over another, the second block's rules kept. Returns the bytes there.
static uint64_t check_placed(Engine* e, uint64_t base1, uint64_t start1, uint64_t base2) {
    static uint64_t lo[4096], hi[4096];
    uint32_t n = 0, in2 = 0;
    uint64_t bytes2 = 0, top2 = 0;
    for (uint32_t i = 0; i < e->n_tensors; i++) {
        const Tensor* t = &e->t[i];
        if (t->off >= e->weights_size) {   // (the embedding and the ids stay in the file)
            CHECK(!t->gpu);
            continue;
        }
        int b2 = e->blk2 && t->gpu >= base2 && t->gpu + t->size <= base2 + e->blk2_size;
        int b1 = t->gpu >= base1 + start1 && t->gpu + t->size <= base1 + e->mem_size;
        CHECK(t->gpu && (b1 || b2) && !(b1 && b2) && (t->gpu - (b2 ? base2 : base1)) % 256 == 0);
        if (b2) {
            in2++, bytes2 += t->size;
            CHECK(t->size >= SPREAD_MIN && i != e->head_idx);
            if (t->gpu + t->size - base2 > top2) top2 = t->gpu + t->size - base2;
        }
        lo[n] = t->gpu, hi[n] = t->gpu + t->size, n++;
    }
    int overlap = 0;
    for (uint32_t a = 0; a < n; a++)
        for (uint32_t b = a + 1; b < n; b++) overlap |= lo[a] < hi[b] && lo[b] < hi[a];
    CHECK(!overlap);
    CHECK(in2 == e->spread_n);
    if (e->blk2) CHECK(top2 + SPREAD_GUARD <= e->blk2_size && e->blk2_next == top2);
    return bytes2;
}

// What engine_init lays out besides the weights (MiB; pc/budget_9b.py, corrected by the console's 4228 at 32K): the
// cache of ctx positions, the RoPE table, the attention's parts for the kernels' 4 or 8 blocks, state and buffers
static double other_mib(uint32_t ctx, int k64) {
    double m = 4228.0 - 3880.15;   // at 32K with kernels.bin
    if (ctx == 65536) m += 264.0 + 8.0;
    if (ctx == 16384) m -= 264.0 - 162.5 + 4.0;   // (the cache: one block and the lendable one, 162.5 MiB)
    if (k64) m += 8.06;
    return m;
}

// engine_init's layouts for the 9B, in its order, with a second block of blk2_mib: the context it ends with (0:
// nothing fits), whether the rows' table and the API's second state are there, and the MiB left after T3 and the
// dictation's work memory.
static uint32_t plan9(Engine* e, int blk2_mib, int* table, int* pin, double* left_mib, uint64_t* moved) {
    const uint64_t BLOCK = 4654ull << 20, TAIL = 376ull << 20, B1 = 1ull << 40, B2 = 1ull << 42;
    const double rows_mib = 65535 * 2304 / MIBF, state_mib = 50.27;
    int spread = blk2_mib >= 64, k64 = blk2_mib >= 320;
    uint32_t ctx = spread && k64 ? 65536 : 32768;
    e->blk2 = spread ? (uint8_t*)(uintptr_t)B2 : NULL, e->blk2_size = spread ? (uint64_t)blk2_mib << 20 : 0;
    e->spread = spread;
    *table = *pin = 0, *moved = 0;
    for (;; ctx /= 2) {
        if (ctx < 16384) return 0;
        e->mem = (uint8_t*)(uintptr_t)B1, e->mem_size = BLOCK, e->blk2_next = 0;
        e->next = (uint64_t)(other_mib(ctx, k64) * MIBF);
        int tab = spread;
        if (tab) {
            e->next += (uint64_t)(rows_mib * MIBF);
            if (e->next > e->mem_size) {
                if (ctx > 16384) continue;
                e->next -= (uint64_t)(rows_mib * MIBF), tab = 0;
            }
        }
        uint64_t start = e->next;
        if (engine_place(e) || (ctx > 16384 && e->mem_size - e->next < TAIL)) continue;
        *moved = check_placed(e, B1, start, B2);
        *table = tab;
        double left = (double)(e->mem_size - e->next) / MIBF - 376.0;
        if (spread && left >= state_mib + 32.0) *pin = 1, left -= state_mib;
        *left_mib = left;
        return ctx;
    }
}

static void real_cases(const char* dir) {
    static Engine e;
    CHECK(read_idx9(&e, dir) == 0);
    if (fails) return;
    uint64_t gpu = 0, biggest = 0;
    for (uint32_t i = 0; i < e.n_tensors; i++)
        if (e.t[i].off < e.weights_size) {
            gpu += e.t[i].size;
            if (e.t[i].size > biggest) biggest = e.t[i].size;
        }
    CHECK(gpu <= e.weights_size && e.weights_size - gpu < 65536);   // (the records cover the GPU part but for padding)
    CHECK(e.t[e.head_idx].size == biggest && biggest > (512ull << 20));   // (lm_head: larger than the block)
    CHECK(e.t[0].off == e.weights_size && e.t[0].fmt == 4);            // (the embedding follows it in the file)
    // expected: {context, table, API's second state} per size of the second block
    static const struct { int mib; uint32_t ctx; int table, pin; } want[] = {
        {0, 32768, 0, 0}, {32, 32768, 0, 0}, {256, 32768, 1, 1}, {320, 32768, 1, 1}, {384, 65536, 1, 0},
        {448, 65536, 1, 0}, {512, 65536, 1, 1}};
    for (unsigned k = 0; k < sizeof(want) / sizeof(want[0]); k++) {
        int table, pin;
        double left = 0;
        uint64_t moved;
        uint32_t ctx = plan9(&e, want[k].mib, &table, &pin, &left, &moved);
        printf("second block %3d MiB: context %u, %u tensors there (%.2f MiB), rows' table %s, API's second state %s, "
               "%.1f MiB left after the voice and the dictation\n", want[k].mib, ctx, e.spread_n, moved / MIBF,
               table ? "yes" : "no", pin ? "yes" : "no", left);
        CHECK(ctx == want[k].ctx && table == want[k].table && pin == want[k].pin);
        if (want[k].mib >= 64) {
            CHECK(moved + (2ull << 20) > ((uint64_t)want[k].mib << 20));   // (the block filled to within 2 MiB)
            CHECK(e.spread_n > 0 && e.spread_n <= 40);
        } else
            CHECK(!e.spread && !moved && e.model == (uint64_t)(1ull << 40) + ((e.next - e.weights_size)));
        if (want[k].mib == 512) CHECK(left >= 32.0);
        if (want[k].mib == 0) CHECK(left > 45.0 && left < 55.0);   // (as measured: 50 MiB free at 32K)
    }
    // the same block twice: the same tensors (the choice does not depend on the run)
    int t1, p1;
    double l1;
    uint64_t m1, m2;
    plan9(&e, 512, &t1, &p1, &l1, &m1);
    static uint64_t at[4096];
    for (uint32_t i = 0; i < e.n_tensors; i++) at[i] = e.t[i].gpu;
    plan9(&e, 512, &t1, &p1, &l1, &m2);
    int same = m1 == m2;
    for (uint32_t i = 0; i < e.n_tensors; i++) same &= at[i] == e.t[i].gpu;
    CHECK(same);
    free(e.t);
}

// ---- a synthetic weights file ------------------------------------------------------------------------------------
static int prog_n, prog_bad;
static float prog_last;
static void prog(void* user, float fraction, const char* what) {
    (void)user, (void)what;
    prog_bad |= fraction < prog_last || fraction > 1.0f;
    prog_n++, prog_last = fraction;
}

#define SY_T 26           // records: the embedding, 24 GPU tensors, the ids
#define SY_COLS 64        // the embedding's columns: rows of 36 bytes
#define SY_ROWS 3000
static void synth_cases(const char* scratch) {
    static Engine e;
    memset(&e, 0, sizeof(e));
    char path[600];
    snprintf(path, sizeof(path), "%s/ext9_weights.bin", scratch);
    e.n_tensors = SY_T, e.t = calloc(SY_T, sizeof(Tensor));
    uint64_t off = 0, rb = SY_COLS / 2 + SY_COLS / 16;
    for (uint32_t i = 1; i < SY_T - 1; i++) {   // (some small, most between 1 and 3 MiB; padding between a few)
        uint64_t size = i % 6 == 0 ? 256 + rnd() % 60000 : (1u << 20) + rnd() % (2u << 20);
        e.t[i].off = off, e.t[i].size = size, e.t[i].rows = 1, e.t[i].cols = 32, e.t[i].fmt = 6;
        off += size + (i % 4 == 0 ? 512 : 0);
    }
    e.weights_size = off;
    e.t[0].off = off, e.t[0].size = SY_ROWS * rb, e.t[0].rows = SY_ROWS, e.t[0].cols = SY_COLS, e.t[0].fmt = 4;
    e.t[SY_T - 1].off = off + SY_ROWS * rb, e.t[SY_T - 1].size = 4 * 2000;
    e.t[SY_T - 1].rows = 2000, e.t[SY_T - 1].fmt = 7;
    e.vocab = 2000, e.head_idx = SY_T - 2;
    size_t file_n = (size_t)(e.t[SY_T - 1].off + e.t[SY_T - 1].size);
    uint8_t* file = malloc(file_n);
    for (size_t i = 0; i < file_n; i++) file[i] = (uint8_t)(rnd() >> 3);
    FILE* f = fopen(path, "wb");
    CHECK(f && fwrite(file, 1, file_n, f) == file_n);
    if (f) fclose(f);
    snprintf(e.weights_path, sizeof(e.weights_path), "%s", path);
    uint64_t gpu = 0;
    for (uint32_t i = 1; i < SY_T - 1; i++) gpu += (e.t[i].size + 255) & ~255ull;

    // in one piece, as without the block
    e.mem = malloc(e.weights_size + 4096), e.mem_size = e.weights_size + 4096, e.next = 100;
    prog_n = prog_bad = 0, prog_last = 0;
    CHECK(engine_place(&e) == 0 && engine_read_weights(&e, prog, NULL) == 0);
    CHECK(e.model == (uint64_t)(uintptr_t)e.mem + 256 && !memcmp(e.mem + 256, file, e.weights_size));
    CHECK(e.t[5].gpu == e.model + e.t[5].off && !e.t[0].gpu && !e.spread_n && prog_n && !prog_bad && prog_last == 1.0f);
    free(e.mem);

    // over two blocks: the second holds about 40 % of the weights
    uint64_t b2 = ((gpu * 2 / 5) + 255) & ~255ull, b1 = gpu + 8192;
    e.spread = 1;
    e.mem = malloc(b1), e.mem_size = b1, e.next = 300;
    e.blk2 = malloc(b2), e.blk2_size = b2, e.blk2_next = 0;
    e.read_more = e.t[0].size;
    prog_n = prog_bad = 0, prog_last = 0;
    CHECK(engine_place(&e) == 0 && engine_read_weights(&e, prog, NULL) == 0);
    uint64_t moved = check_placed(&e, (uint64_t)(uintptr_t)e.mem, 300, (uint64_t)(uintptr_t)e.blk2);
    int same = 1;
    for (uint32_t i = 1; i < SY_T - 1; i++) same &= !memcmp((void*)(uintptr_t)e.t[i].gpu, file + e.t[i].off, e.t[i].size);
    CHECK(same && e.spread_n > 2 && moved + (1u << 20) > b2 && moved <= b2);
    // (the bar: the weights are not the whole of it while the embedding's rows are still to be read)
    CHECK(prog_n && !prog_bad && prog_last < 1.0f && prog_last > 0.9f);
    printf("synthetic file: %u tensors (%.1f MiB) read in one piece and over two blocks (%u in the second, %.1f of "
           "%.1f MiB): the same bytes\n", SY_T - 2, gpu / MIBF, e.spread_n, moved / MIBF, b2 / MIBF);
    // the engine's block too small for what is left: nothing placed, both blocks as they were
    e.mem_size = gpu - b2 - (2u << 20), e.next = 300, e.blk2_next = 0;
    CHECK(engine_place(&e) == -1 && e.next == 300 && e.blk2_next == 0 && !e.spread_n && !e.t[3].gpu);
    e.mem_size = b1;
    // a second block of nothing but the guard: every tensor in the engine's block
    e.blk2_size = SPREAD_GUARD, e.next = 300;
    CHECK(engine_place(&e) == 0 && e.spread_n == 0 && e.blk2_next == 0);
    e.blk2_size = b2;

    // a file cut short: the load fails
    snprintf(path, sizeof(path), "%s/ext9_cut.bin", scratch);
    f = fopen(path, "wb");
    fwrite(file, 1, (size_t)(e.weights_size / 2), f);
    fclose(f);
    char keep[sizeof(e.weights_path)];
    memcpy(keep, e.weights_path, sizeof(keep));
    snprintf(e.weights_path, sizeof(e.weights_path), "%s", path);
    e.next = 300, e.blk2_next = 0, e.error[0] = 0;
    CHECK(engine_place(&e) == 0 && engine_read_weights(&e, NULL, NULL) == -1 && strstr(e.error, "incomplete"));
    memcpy(e.weights_path, keep, sizeof(keep));
    remove(path);

    // ---- the rows: synthetic assets (64 draft rows, 300 extra ones) ----
    char dir[600], p[700];
    snprintf(dir, sizeof(dir), "%s", scratch);
    uint32_t nd = 64, nx = 300, extra[300];
    for (uint32_t i = 0, t = 3; i < nx; i++, t += 1 + rnd() % 9) extra[i] = t;   // (ascending, below SY_ROWS)
    CHECK(extra[nx - 1] < SY_ROWS);
    {
        uint8_t m[152 + 12 * 36] = {0};
        uint64_t tsize = nd * rb;
        memcpy(m, "PMTP", 4), memcpy(m + 4, &nd, 4), memcpy(m + 144, &tsize, 8);
        snprintf(p, sizeof(p), "%s/mtp.idx", dir);
        f = fopen(p, "wb"), fwrite(m, 1, sizeof(m), f), fclose(f);
        snprintf(p, sizeof(p), "%s/rows_extra.bin", dir);
        f = fopen(p, "wb"), fwrite("PROW", 1, 4, f), fwrite(&nx, 4, 1, f), fwrite(extra, 4, nx, f), fclose(f);
    }
    rows_setup(&e, dir);
    CHECK(e.row_nd == nd && e.row_nx == nx && e.row_slot && e.row_extra);
    e.rowtab = (uint64_t)(uintptr_t)calloc(nd + nx, rb);
    e.ids = malloc(2000 * 4);
    for (uint32_t r = 0; r < 2000; r++) e.ids[r] = 1999 - r;   // (lm_head's row r is token 1999 - r)
    CHECK(rows_slot(&e, extra[7]) == (int32_t)(nd + 7));    // (known from the list alone)
    e.fd = open(e.weights_path, O_RDONLY | O_BINARY);
    said = 0, prog_n = prog_bad = 0, prog_last = 0;
    rows_load(&e, prog, NULL);
    int rows_ok = 1, slots_ok = 1;
    for (uint32_t i = 0; i < nx; i++) {
        rows_ok &= !memcmp((uint8_t*)(uintptr_t)e.rowtab + (nd + i) * rb, file + e.t[0].off + extra[i] * rb, rb);
        slots_ok &= rows_slot(&e, extra[i]) == (int32_t)(nd + i) || e.ids[1999 - extra[i]] < nd;
    }
    CHECK(rows_ok && slots_ok && said == 1 && prog_n && !prog_bad);
    // the draft rows: their slots are lm_head's rows, and count only once spec_load has read them
    uint32_t draft_tok = e.ids[5], far_tok = 2;   // (token 2: not in the list, its row 1997 is no draft row)
    CHECK(rows_slot(&e, draft_tok) == -1 || rows_slot(&e, draft_tok) >= (int32_t)nd);
    e.row_nd_ok = 1;
    CHECK(rows_slot(&e, draft_tok) == 5 && rows_slot(&e, far_tok) == -1 && rows_slot(&e, SY_ROWS) == -1);
    printf("rows: %u extra rows read from the embedding as the file has them; slots of the draft rows after their "
           "table is read\n", nx);
    // a weights file that ends inside the embedding: the extra rows stay on the disk, the draft rows' slots stay
    close(e.fd);
    snprintf(path, sizeof(path), "%s/ext9_cut.bin", scratch);
    f = fopen(path, "wb");
    fwrite(file, 1, (size_t)(e.t[0].off + 100 * rb), f);
    fclose(f);
    e.fd = open(path, O_RDONLY | O_BINARY);
    said = 0;
    rows_load(&e, NULL, NULL);
    CHECK(said == 1 && rows_slot(&e, extra[200]) == -1 && rows_slot(&e, draft_tok) == 5);
    close(e.fd);
    remove(path);
    rows_drop(&e);
    CHECK(!e.row_slot && !e.row_nd && !e.row_nx && rows_slot(&e, draft_tok) == -1);
    // lists that are not valid: not ascending, a token past the embedding, cut short; no files at all
    static const int bad[3] = {0, 1, 2};
    for (int b = 0; b < 3; b++) {
        uint32_t x[4] = {5, 9, 9, 40}, n = 4;
        if (bad[b] == 1) x[2] = 12, x[3] = SY_ROWS;
        if (bad[b] == 2) x[2] = 12, n = 9;
        snprintf(p, sizeof(p), "%s/rows_extra.bin", dir);
        f = fopen(p, "wb"), fwrite("PROW", 1, 4, f), fwrite(&n, 4, 1, f), fwrite(x, 4, 4, f), fclose(f);
        rows_setup(&e, dir);
        CHECK(e.row_nd == nd && e.row_nx == 0 && e.row_slot);
        rows_drop(&e);
    }
    snprintf(p, sizeof(p), "%s/rows_extra.bin", dir), remove(p);
    snprintf(p, sizeof(p), "%s/mtp.idx", dir), remove(p);
    rows_setup(&e, dir);
    CHECK(!e.row_nd && !e.row_nx && !e.row_slot);
    remove(e.weights_path);
    free(file);
}

int main(int argc, char** argv) {
    if (argc != 3) {
        printf("usage: ext9_test ASSETS SCRATCH\n");
        return 2;
    }
    pick_cases();
    real_cases(argv[1]);
    synth_cases(argv[2]);
    // the real assets: the table's shape (the slots are 16 bits: one extra row less than the list has)
    static Engine e;
    CHECK(read_idx9(&e, argv[1]) == 0);
    rows_setup(&e, argv[1]);
    CHECK(e.row_nd == 32768 && e.row_nx == 32767 && e.row_slot && e.row_extra);
    uint32_t in_tab = 0;
    for (uint32_t i = 0; e.row_slot && i < e.t[0].rows; i++) in_tab += e.row_slot[i] != 0xFFFF;
    CHECK(in_tab == 32767);
    printf("the 9B's assets: %u draft rows + %u extra rows, %.1f MiB of table\n", e.row_nd, e.row_nx,
           (e.row_nd + e.row_nx) * 2304.0 / MIBF);
    printf("%d checks, %d failed\n", checks, fails);
    return fails != 0;
}
