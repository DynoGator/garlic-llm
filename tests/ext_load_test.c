// Host test of the 27B's two views and its weights in one or two blocks (chat/engine_view.inc, included as engine.c
// includes it). model.idx is read as engine.c's load_index reads a 27B one (its core records, then the extension's).
//
//   ext_load_test IDX WEIGHTS OUTDIR   (a converted file with its extension: tests/ref27_synthetic_test.py makes one)
//     the core in one block, the whole model in one block and in two (the second smaller than the model, so that
//     both hold tensors): every tensor read from the file and compared with it, and for each the file as the GPU
//     would see it (OUTDIR/core.bin, whole1.bin, whole2.bin: the file with every loaded tensor written back from where
//     it was loaded), on which ref27_synthetic_test.py runs the engine's arithmetic: the same logits in one block and
//     in two, and the original model's;
//     a weights file without its extension (the core alone): the index says where the extension ends, the file does
//     not reach it, so neither the app (engine_ext_ready) nor the engine counts on a second block;
//     a weights file cut short: the load fails, and neither the bytes it reports nor the progress it shows count
//     the piece that was not read;
//   ext_load_test --plan IDX           (the real model.idx, without its weights)
//     the layouts the engine tries with a second block of 0, 320, 384, 448 and 512 MiB, with and without kernels for
//     32K, each tensor of the view placed whole in one block or the other: which one it starts with, and whether
//     the MTP head (its weights, cache and buffers: chat/engine_spec27.inc) fits after it. And a second block with
//     a weights file that has no extension yet: the core fits in the lean mode's block, not in the normal mode's.
// Build: zig cc -std=gnu99 -Wall -Wextra -g -O1 -I chat tests/ext_load_test.c -o build/ext_load_test.exe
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
static __attribute__((unused)) void say(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    printf("  (engine) ");
    vprintf(fmt, ap);
    printf("\n");
    va_end(ap);
}
static void fail(Engine* e, const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(e->error, sizeof(e->error), fmt, ap);
    va_end(ap);
}

#include "engine_view.inc"

static uint8_t* slurp(const char* path, size_t* n) {
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
#ifdef _WIN32
    long long sz = _ftelli64(f);
#else
    long long sz = (long long)ftello(f);
#endif
    fseek(f, 0, SEEK_SET);
    uint8_t* d = malloc((size_t)sz + 1);
    if (d && fread(d, 1, (size_t)sz, f) != (size_t)sz) free(d), d = NULL;
    fclose(f);
    *n = (size_t)sz;
    return d;
}

// model.idx as load_index reads a 27B one (PMT5): the core's layers and lm_head, then the extension
static int read_idx(Engine* e, const char* path) {
    size_t size;
    uint8_t* d = slurp(path, &size);
    if (!d || memcmp(d, "PMT5", 4)) return -1;
    uint32_t v[10], x[16];
    memcpy(v, d + 4, 40);
    e->n_layers = v[0], e->hidden = v[1], e->vocab = v[6];
    memcpy(e->weights_path, d + 52, 128);
    memcpy(&e->weights_size, d + 180, 8);
    memcpy(&e->n_tensors, d + 188, 4);
    memcpy(x, d + 192, 64);
    e->full_mask = x[5] | (uint64_t)x[6] << 32;
    e->packs = (x[8] >> 5) & 1;
    e->head_res = x[10], e->n_groups = x[11], e->gdn_n = x[12];
    e->win = e->win_idx = x[14], e->win_fa = x[15];
    uint32_t n_ext = (x[8] >> 6) & 1 ? t27_ext_count(d, size, 256 + (size_t)e->n_tensors * 36) : 0;
    size_t mtp_at = 256 + (size_t)e->n_tensors * 36 + 48 + (size_t)n_ext * 36;
    uint32_t n_mtp = n_ext && ((x[8] >> 7) & 1) ? t27_mtp_count(d, size, mtp_at) : 0;
    e->layer_base = calloc(e->n_layers, 4);
    for (uint32_t i = 0, b = 2; i < e->n_layers; i++) {
        e->layer_base[i] = b;
        b += (e->full_mask >> i & 1) ? 8 : e->gdn_n;
    }
    e->t = calloc(e->n_tensors + n_ext + n_mtp, sizeof(Tensor));
    for (uint32_t i = 0; i < e->n_tensors; i++) {
        const uint8_t* r = d + 256 + (size_t)i * 36;
        memcpy(&e->t[i].off, r, 8), memcpy(&e->t[i].size, r + 8, 8), memcpy(&e->t[i].rows, r + 16, 4);
        memcpy(&e->t[i].cols, r + 20, 4), memcpy(&e->t[i].scales, r + 24, 8), memcpy(&e->t[i].fmt, r + 32, 4);
    }
    e->t27_extra = e->n_tensors - (e->packs ? 8 : 5);
    e->head_idx = e->t27_extra - 1;
    e->core.n_layers = e->n_layers, e->core.full_mask = e->full_mask, e->core.layer_base = e->layer_base;
    e->core.head_idx = e->head_idx, e->core.head_res = e->head_res, e->core.n_groups = e->n_groups;
    e->core.packs = e->packs;
    int r = n_ext ? t27_ext_read(e, d, size, 256 + (size_t)e->n_tensors * 36) : 0;
    if (e->ext_recs) e->whole_base = calloc(e->n_layers + e->ext_n_layers, 4);
    if (!r && n_mtp) r = t27_mtp_read(e, d, size, mtp_at);
    free(d);
    return r;
}

static uint64_t view_bytes(Engine* e, uint32_t* list, uint32_t* n) {
    uint64_t total = 0;
    *n = t27_gpu_list(e, list);
    for (uint32_t k = 0; k < *n; k++) total += e->t[list[k]].size + 256;
    return total;
}

// One way of loading: the view, the blocks (block 2 of blk2 bytes; 0: none), placed, read, compared with the file,
// written out as the GPU would see it
static void load_case(Engine* e, const uint8_t* file, size_t file_n, int whole, uint64_t blk2, const char* out) {
    static uint32_t list[4096];
    uint32_t n;
    t27_view(e, whole);
    uint64_t need = whole ? view_bytes(e, list, &n) : e->weights_size + 256;
    if (!whole) n = 0;
    uint64_t b1 = blk2 ? need - blk2 + 64 * 1024 : need;   // (the first block too small for the model alone)
    e->mem = malloc(b1), e->mem_size = b1, e->next = 0;
    e->blk2 = blk2 ? malloc(blk2) : NULL, e->blk2_size = blk2, e->blk2_next = 0;
    int placed = engine_place(e) == 0, read = placed && engine_read_weights(e, NULL, NULL) == 0;
    CHECK(placed && read);
    uint32_t m = whole ? t27_gpu_list(e, list) : 0, in2 = 0, same = 1;
    if (!whole)   // (the core: the file's GPU part in one piece)
        same = read && !memcmp((void*)(uintptr_t)e->model, file, e->weights_size);
    for (uint32_t k = 0; read && k < m; k++) {
        const Tensor* t = &e->t[list[k]];
        same &= t->gpu && t->off + t->size <= file_n && !memcmp((void*)(uintptr_t)t->gpu, file + t->off, t->size);
        in2 += e->blk2 && t->gpu >= (uint64_t)(uintptr_t)e->blk2 && t->gpu < (uint64_t)(uintptr_t)e->blk2 + blk2;
    }
    CHECK(same);
    if (blk2) CHECK(in2 > 0 && in2 < m);
    uint8_t* img = malloc(file_n);   // the file as the GPU sees it: every loaded tensor from where it was loaded
    memcpy(img, file, file_n);
    if (!whole && read) memcpy(img, (void*)(uintptr_t)e->model, e->weights_size);
    for (uint32_t k = 0; read && k < m; k++)
        memcpy(img + e->t[list[k]].off, (void*)(uintptr_t)e->t[list[k]].gpu, e->t[list[k]].size);
    FILE* f = fopen(out, "wb");
    fwrite(img, 1, file_n, f);
    fclose(f);
    printf("%s: %s, %u layers, lm_head %u rows; %s, %u tensors in the second block (%llu KiB of %llu)\n", out,
           whole ? "the whole model" : "the core", e->n_layers, e->head_res, same ? "every tensor as in the file" :
           "DIFFERENT", in2, (unsigned long long)(e->blk2_next >> 10), (unsigned long long)(blk2 >> 10));
    free(img), free(e->mem), free(e->blk2);
}

// A weights file cut at `cut` bytes, loaded in the view `whole`: the load must fail, having counted and shown as
// progress only the pieces read whole (in the file's order, up to the first that does not fit before the cut)
static int prog_n;
static float prog_last;
static void prog(void* user, float fraction, const char* what) {
    (void)user, (void)what;
    prog_n++, prog_last = fraction;
}
static void short_case(Engine* e, const uint8_t* file, size_t file_n, int whole, uint64_t cut, const char* path) {
    static uint32_t list[4096];
    uint32_t n = 0;
    FILE* f = fopen(path, "wb");
    fwrite(file, 1, (size_t)cut, f);
    fclose(f);
    char keep[sizeof(e->weights_path)];
    memcpy(keep, e->weights_path, sizeof(keep));
    snprintf(e->weights_path, sizeof(e->weights_path), "%s", path);
    t27_view(e, whole);
    uint64_t need = whole ? view_bytes(e, list, &n) : e->weights_size + 256, total = 0, want = 0;
    uint32_t want_n = 0;
    if (!whole) {
        total = e->weights_size;   // (one piece)
    } else {
        for (uint32_t a = 1; a < n; a++)
            for (uint32_t b = a; b > 0 && e->t[list[b - 1]].off > e->t[list[b]].off; b--) {
                uint32_t x = list[b];
                list[b] = list[b - 1], list[b - 1] = x;
            }
        int open_ = 1;
        for (uint32_t k = 0; k < n; k++) {
            const Tensor* t = &e->t[list[k]];
            total += t->size;
            open_ = open_ && t->off + t->size <= cut;
            if (open_) want += t->size, want_n++;
        }
    }
    e->mem = malloc(need), e->mem_size = need, e->next = 0;
    e->blk2 = NULL, e->blk2_size = 0, e->blk2_next = 0;
    prog_n = 0, prog_last = -1.0f, e->error[0] = 0;
    int placed = engine_place(e) == 0, r = placed ? engine_read_weights(e, prog, NULL) : 0;
    unsigned long long got = ~0ull, of = ~0ull;
    const char* p = strchr(e->error, '(');
    if (p) sscanf(p, "(%llu of %llu", &got, &of);
    CHECK(placed && r == -1);
    CHECK(got == want && of == total && want < total);
    CHECK(prog_n == (int)want_n && (want_n ? prog_last == (float)want / (float)total : prog_last == -1.0f));
    CHECK(whole ? want_n > 0 && want_n < n : want == 0);
    printf("%s cut at %llu of %llu bytes: the load fails, %llu of %llu bytes read, progress shown %d times (last %.3f)\n",
           whole ? "the whole model's file" : "the core's file", (unsigned long long)cut, (unsigned long long)file_n,
           got, of, prog_n, prog_n ? prog_last : 0.0f);
    free(e->mem);
    memcpy(e->weights_path, keep, sizeof(keep));
    remove(path);
}

// --plan: with the real model.idx, which layout the engine starts with for each second block. The engine's block is
// 5070 MiB (measured), 34 less in the normal mode the app takes with a second block of 320 MiB or more; besides the
// weights each layout lays out its cache, state and buffers (pc/budget_27b.py, corrected by the console: the core at
// 16K 184.5 MiB, the whole model 186.0 with the window, 273.1 without, 292.1 at 32K).
static void plan(Engine* e) {
    static const int sizes[] = {0, 256, 320, 384, 448, 512};
    // (expected, without and with kernels for 32K: 0 core, 1 whole 16K with the window, 2 whole 16K without, 3 whole 32K)
    static const int want[2][6] = {{0, 1, 1, 2, 2, 2}, {0, 1, 1, 3, 3, 3}};
    // (the MTP head after it: only with 512 MiB, at 16K and at 32K)
    static const int want_head[2][6] = {{0, 0, 0, 0, 0, 1}, {0, 0, 0, 0, 0, 1}};
    for (int k32 = 0; k32 < 2; k32++)
        for (int s = 0; s < 6; s++) {
            uint64_t blk2 = (uint64_t)sizes[s] << 20, ui = sizes[s] >= 320 ? 34 : 0;
            e->blk2 = blk2 ? (uint8_t*)(uintptr_t)(1ull << 41) : NULL, e->blk2_size = blk2;
            e->win = e->win_idx;
            t27_layout_first(e, blk2 > 0, k32 ? 32768 : 16384);
            int tries = 0, got = -1;
            for (;;) {
                double other = !e->whole ? 184.5 : e->max_seq > 16384 ? 292.1 : e->win ? 186.0 : 273.1;
                e->mem = (uint8_t*)(uintptr_t)(1ull << 40), e->next = 0;
                e->mem_size = (uint64_t)((5070 - ui - other) * 1048576.0);
                tries++;
                if (engine_place(e) == 0) {
                    got = !e->whole ? 0 : e->max_seq > 16384 ? 3 : e->win ? 1 : 2;
                    break;
                }
                if (!t27_layout_next(e)) break;
            }
            // the head, if the file has it: its buffers (Hc, hx, O, E with the pairs it missed while it rested, the
            // rows' logits, raw and xs of the 47 Gated DeltaNet layers: 14.7 MiB) and its cache (6.55 MiB per 8192
            // positions) in the engine's block, its weights wherever they fit; 1 MiB of the engine's block stays free
            int head = 0;
            if (got > 0 && e->mtp_recs) {
                uint64_t buf = (uint64_t)((14.7 + 6.55 * (e->max_seq / 8192)) * 1048576.0);
                if (e->mem_size - e->next >= buf) {
                    uint64_t n0 = e->next, b0 = e->blk2_next;
                    e->next += buf;
                    head = engine_place_head(e) == 0 && e->mem_size - e->next >= (1u << 20);
                    if (!head) e->next = n0, e->blk2_next = b0;
                }
            }
            static const char* names[] = {"the core (as without the block), 16K with the window",
                                          "the whole model, 16K with the window", "the whole model, 16K without it",
                                          "the whole model, 32K"};
            printf("second block %3d MiB, %s: %s after %d tries%s; first block %.1f MiB left, second %.1f\n", sizes[s],
                   k32 ? "kernels for 32K" : "16K kernels", got < 0 ? "NOTHING FITS" : names[got], tries,
                   !e->mtp_recs ? "" : head ? ", and the MTP head" : ", no room for the MTP head",
                   got < 0 ? 0.0 : (e->mem_size - e->next) / 1048576.0,
                   got < 0 || !e->whole ? 0.0 : (e->blk2_size - e->blk2_next) / 1048576.0);
            CHECK(got == want[k32][s]);
            if (e->mtp_recs) CHECK(head == want_head[k32][s]);
        }
    // A second block, but a weights file without its extension: the engine leaves the block unused and loads the core
    // (engine.c). The app keeps the lean mode then (main.c asks engine_ext_ready first): in the normal mode the
    // engine's block is 34 MiB smaller and the core does not fit in it.
    for (int normal = 0; normal < 2; normal++) {
        e->blk2 = NULL, e->blk2_size = 0, e->win = e->win_idx;
        t27_layout_first(e, 0, 16384);
        int fits = 0;
        do {
            e->mem = (uint8_t*)(uintptr_t)(1ull << 40), e->next = 0;
            e->mem_size = (uint64_t)((5070 - (normal ? 34 : 0) - 184.5) * 1048576.0);
            fits = engine_place(e) == 0;
        } while (!fits && t27_layout_next(e));
        printf("second block but no extension in the file, %s mode: the core %s\n", normal ? "normal" : "lean",
               fits ? "fits" : "DOES NOT FIT");
        CHECK(fits == !normal);
    }
}

int main(int argc, char** argv) {
    static Engine e;
    if (argc == 3 && !strcmp(argv[1], "--plan")) {
        CHECK(read_idx(&e, argv[2]) == 0 && e.ext_recs);
        if (!fails) plan(&e);
    } else if (argc == 4) {
        CHECK(read_idx(&e, argv[1]) == 0 && e.ext_recs);
        snprintf(e.weights_path, sizeof(e.weights_path), "%s", argv[2]);
        CHECK(t27_ext_present(&e));
        size_t n;
        uint8_t* file = slurp(argv[2], &n);
        char out[600];
        // the core: as without the block (the core's lm_head, the layer left out)
        snprintf(out, sizeof(out), "%s/core.bin", argv[3]);
        load_case(&e, file, n, 0, 0, out);
        // the whole model in one block, and in two
        snprintf(out, sizeof(out), "%s/whole1.bin", argv[3]);
        load_case(&e, file, n, 1, 0, out);
        t27_view(&e, 1);
        static uint32_t list[4096];
        uint32_t m;
        uint64_t all = view_bytes(&e, list, &m);
        snprintf(out, sizeof(out), "%s/whole2.bin", argv[3]);
        load_case(&e, file, n, 1, (all / 2 + 255) & ~255ull, out);
        // the views' shapes: the whole model has the left-out layers back, lm_head whole; the core as the file says
        t27_view(&e, 1);
        CHECK(e.n_layers == e.core.n_layers + e.ext_n_layers && e.head_res == e.ext_head_rows && !e.packs);
        t27_view(&e, 0);
        CHECK(e.n_layers == e.core.n_layers && e.head_idx == e.core.head_idx && e.packs == e.core.packs);
        // the extension's end from the index alone (what the app asks before it counts on a second block), against
        // the file with it, a file with the core alone and no file
        size_t in;
        uint8_t* idx = slurp(argv[1], &in);
        char named[129];
        uint64_t end = idx ? t27_idx_ext_end(idx, in, named) : 0;
        CHECK(end == e.ext_off + e.ext_size && end <= n && t27_file_has(argv[2], end));
        free(idx);
        snprintf(out, sizeof(out), "%s/core_only.bin", argv[3]);
        FILE* f = fopen(out, "wb");
        fwrite(file, 1, (size_t)e.ext_off, f);
        fclose(f);
        char keep[sizeof(e.weights_path)];
        memcpy(keep, e.weights_path, sizeof(keep));
        snprintf(e.weights_path, sizeof(e.weights_path), "%s", out);
        CHECK(!t27_file_has(out, end) && !t27_ext_present(&e));
        remove(out);
        CHECK(!t27_file_has(out, end) && !t27_ext_present(&e));
        memcpy(e.weights_path, keep, sizeof(keep));
        printf("the extension ends at %llu: the file has it; a file with the core alone (%llu bytes) and no file do "
               "not\n", (unsigned long long)end, (unsigned long long)e.ext_off);
        // a file cut short, in both views
        snprintf(out, sizeof(out), "%s/short.bin", argv[3]);
        short_case(&e, file, n, 0, e.weights_size / 2, out);
        short_case(&e, file, n, 1, (uint64_t)n * 6 / 10, out);
        free(file);
    } else {
        printf("usage: ext_load_test IDX WEIGHTS OUTDIR | ext_load_test --plan IDX\n");
        return 2;
    }
    printf("%d checks, %d failed\n", checks, fails);
    return fails != 0;
}
