// Host test of the second block's start-up protection (the 27B):
//  - chat/ext_try.inc, the one-try marker, through starts in main.c's order: written and synced before the bridge is
//    asked, gone when the GPU self-test has ended, or at once when no block came; a start that ends before that (the
//    video's start, the self-test itself) makes the next one go without asking, and the one after asks again; closing
//    the app while the weights load leaves no marker; a marker that cannot be written does not stop the start;
//  - chat/engine_blk2test.inc, the block's part of the GPU self-test, with a stub GPU that runs the "add" kernel on
//    the PC's memory: right when the GPU reads and writes the block as the CPU does, an error that names the second
//    block when it reads something else, loses what it writes, keeps old data in a new submission or does not finish;
//    in every case the block's bytes are left as they were and the first block's buffer is given back.
// Build and run (from the repository's root):
//   zig cc -std=gnu99 -Wall -Wextra -g -O1 -I chat tests/ext_try_test.c -o build/ext_try_test.exe
//   && build/ext_try_test.exe build
// The argument is a scratch folder for the marker.
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#ifdef _WIN32
#include <io.h>
#define test_commit _commit
#else
#include <unistd.h>
#define test_commit fsync
#endif

#include "engine.h"

static int checks, fails;
#define CHECK(c)                                                                \
    do {                                                                        \
        checks++;                                                               \
        if (!(c)) fails++, printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
    } while (0)

// ---- the marker ----
static char try_path[512];
static int syncs, sync_size;   // calls of the sync, and the marker's size on the disk at the last one
static long file_size(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fclose(f);
    return n;
}
static int marker(void) { return file_size(try_path) >= 0; }
static int test_sync(int f) {
    syncs++;
    int r = test_commit(f);
    sync_size = (int)file_size(try_path);
    return r;
}
#define EXT_TRY_FILE try_path
#define EXT_TRY_SYNC(f) test_sync(f)
#include "ext_try.inc"

// One start, in main.c's and engine_init's order. `block`: what the bridge would hand over. `end`: where it ends.
enum { RUNS, ENDS_AT_VIDEO, ENDS_IN_SELFTEST, ENDS_AT_WEIGHTS };
static int asked, wrote_last, at_bridge, at_video, at_weights;
static void (*selftest_done)(void);
static void done_hook(void) { ext_try_end(); }
static uint64_t start(uint64_t block, int end) {
    uint64_t size = 0;
    selftest_done = NULL;
    asked = ext_try_begin(&wrote_last);
    at_bridge = marker();
    if (asked) size = block;   // (ext_mem_open)
    if (size) selftest_done = done_hook;
    else ext_try_end();
    at_video = marker();
    if (end == ENDS_AT_VIDEO || end == ENDS_IN_SELFTEST) return size;   // (video_init ... gpu_selftest)
    if (selftest_done) selftest_done();
    at_weights = marker();
    return size;   // (ENDS_AT_WEIGHTS: the app closed on the loading bar; RUNS: it went on)
}

static void marker_tests(const char* dir) {
    const uint64_t B = 512ull << 20;
    snprintf(try_path, sizeof(try_path), "%s/ext_try_test_marker.txt", dir);
    remove(try_path);
    // a start with the block: the marker is on the disk, synced, when the bridge is asked and through the video's
    // start; gone before the weights
    CHECK(start(B, RUNS) == B && asked && wrote_last && at_bridge && at_video && !at_weights && !marker());
    CHECK(syncs == 1 && sync_size > 60);
    CHECK(!ext_try_end());   // (once)
    // the app closed while the weights load: nothing left, the next start asks
    CHECK(start(B, ENDS_AT_WEIGHTS) == B && !marker());
    CHECK(start(B, RUNS) == B && asked && syncs == 3);
    // a start that ends at the video's start with the block: the marker stays; the next one deletes it before
    // anything else, does not ask and writes none; the one after asks again
    CHECK(start(B, ENDS_AT_VIDEO) == B && marker());
    CHECK(start(B, RUNS) == 0 && !asked && !wrote_last && !at_bridge && !at_video && !at_weights && syncs == 4);
    CHECK(start(B, RUNS) == B && asked && at_video && !marker() && syncs == 5);
    // the same when it ends in the GPU self-test; and when the start without the block ends early too, the next asks
    CHECK(start(B, ENDS_IN_SELFTEST) == B && marker());
    CHECK(start(B, ENDS_AT_VIDEO) == 0 && !asked && !marker());
    CHECK(start(B, RUNS) == B && asked && !marker());
    // every other start that fails: with, without, with, without
    for (int i = 0; i < 4; i++) {
        uint64_t got = start(B, ENDS_IN_SELFTEST);
        CHECK(i & 1 ? got == 0 && !asked && !marker() : got == B && asked && marker());
    }
    CHECK(start(B, RUNS) == B && !marker());
    // no block from the bridge: the marker goes at once, wherever the start ends
    CHECK(start(0, RUNS) == 0 && asked && wrote_last && at_bridge && !at_video && !marker());
    CHECK(start(0, ENDS_AT_VIDEO) == 0 && asked && at_bridge && !at_video && !marker());
    CHECK(start(0, ENDS_IN_SELFTEST) == 0 && asked && !marker());
    CHECK(start(B, RUNS) == B && asked);
    // a marker from a start that ended early, and a bridge with nothing this time
    CHECK(start(B, ENDS_AT_VIDEO) == B && marker());
    CHECK(start(0, RUNS) == 0 && !asked && !marker());
    CHECK(start(0, RUNS) == 0 && asked && !marker());
    // the marker's own text says what it is
    CHECK(start(B, ENDS_AT_VIDEO) == B);
    char text[400] = {0};
    FILE* f = fopen(try_path, "rb");
    size_t n = f ? fread(text, 1, sizeof(text) - 1, f) : 0;
    if (f) fclose(f);
    CHECK(n > 60 && !strncmp(text, "Garlic LLM", 10) && strstr(text, "second block") && text[n - 1] == '\n');
    CHECK(start(B, RUNS) == 0 && !marker());
    // a marker that cannot be written (no such folder): the start asks for the block all the same, nothing to delete
    int s0 = syncs;
    snprintf(try_path, sizeof(try_path), "%s/no_such_folder_ext_try/marker.txt", dir);
    CHECK(start(B, RUNS) == B && asked && !wrote_last && !at_bridge && !at_video && syncs == s0);
    CHECK(!ext_try_armed && !ext_try_end());
}

// ---- the block's part of the GPU self-test ----
void* eng_ext_addr;
uint64_t eng_ext_size;
static char said[400];
static void say(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(said, sizeof(said), fmt, ap);
    va_end(ap);
}
static void fail(Engine* e, const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(e->error, sizeof(e->error), fmt, ap);
    va_end(ap);
}
static float arena[1024];   // the first block
static uint64_t gpu_alloc(Engine* e, uint64_t size) {
    if (e->next + size > e->mem_size) return 0;
    uint64_t at = e->next;
    e->next += size;
    return (uint64_t)(uintptr_t)e->mem + at;
}
// the stub GPU: dispatches of a submission run when it is submitted, dst[i] += src[i]
enum { GOOD, READS_ZEROS, LOSES_WRITES, STALE_IN_2ND, NEVER_ENDS, WRONG_ARGS };
static int gpu_mode, submissions, dispatches, queued, shape_errors;
static struct { float *dst, *src; uint32_t n; } queue[8], cur;
static float seen[256];   // what the GPU saw in the block at its first submission (STALE_IN_2ND)
static int in_block(const float* p) {
    return eng_ext_addr && (const uint8_t*)p >= (const uint8_t*)eng_ext_addr &&
           (const uint8_t*)p < (const uint8_t*)eng_ext_addr + eng_ext_size;
}
static uint64_t test_args(const char* spec, uint64_t dst, uint64_t src, uint32_t n) {
    shape_errors += strcmp(spec, "ppu") != 0;
    cur.dst = (float*)(uintptr_t)dst, cur.src = (float*)(uintptr_t)src, cur.n = n;
    return 0;
}
#define args(e, spec, ...) ((void)(e), test_args(spec, __VA_ARGS__))
static GpuKernel k_add_stub;
static void begin(Engine* e) { (void)e, queued = 0; }
static void dispatch(Engine* e, const GpuKernel* k, uint64_t a, uint32_t groups, uint32_t threads) {
    (void)a;
    shape_errors += k != e->k_add || groups * threads != cur.n || queued == 8;
    if (queued < 8) queue[queued++] = cur;
    dispatches++;
}
static int submit(Engine* e) {
    submissions++;
    e->last_gpu_seconds = 0.001;
    if (gpu_mode == NEVER_ENDS) {
        fail(e, "GPU did not finish");
        return -1;
    }
    if (submissions == 1 && eng_ext_addr) memcpy(seen, eng_ext_addr, sizeof(seen));
    for (int d = 0; d < queued; d++) {
        float *dst = queue[d].dst, *src = queue[d].src;
        for (uint32_t i = 0; i < queue[d].n; i++) {
            float s = src[i];
            if (in_block(src) && gpu_mode == READS_ZEROS) s = 0.0f;
            if (in_block(src) && gpu_mode == STALE_IN_2ND && submissions > 1) s = seen[i];
            if (in_block(dst) && gpu_mode == LOSES_WRITES) continue;
            dst[i] += s;
        }
    }
    return 0;
}
#include "engine_blk2test.inc"

static float block[1024];   // the second block (its first 4 KiB)
static int run(Engine* e, int mode) {
    gpu_mode = mode, submissions = dispatches = 0;
    said[0] = e->error[0] = 0;
    for (int i = 0; i < 1024; i++) block[i] = 1000.0f + i, arena[i] = -7.0f;
    return gpu_selftest_blk2(e);
}
static int block_as_found(void) {
    for (int i = 0; i < 1024; i++)
        if (block[i] != 1000.0f + i) return 0;
    return 1;
}

static void selftest_tests(void) {
    static Engine e;
    e.mem = (uint8_t*)arena, e.mem_size = sizeof(arena), e.next = 512;
    e.k_add = &k_add_stub;
    // without a block, or with one too small to test: nothing runs
    eng_ext_addr = NULL, eng_ext_size = 0;
    CHECK(run(&e, GOOD) == 0 && submissions == 0 && !said[0] && e.next == 512);
    eng_ext_addr = block, eng_ext_size = 512;
    CHECK(run(&e, GOOD) == 0 && submissions == 0 && block_as_found());
    // a block the GPU reads and writes as the CPU does
    eng_ext_addr = block, eng_ext_size = sizeof(block);
    CHECK(run(&e, GOOD) == 0 && submissions == 2 && dispatches == 3 && shape_errors == 0);
    CHECK(strstr(said, "second block ok") && !e.error[0] && e.next == 512 && block_as_found());
    // a GPU that reads something else there, loses what it writes there, or keeps the first submission's data
    CHECK(run(&e, READS_ZEROS) == -1 && strstr(e.error, "second block, read by the GPU") && submissions == 1);
    CHECK(strstr(e.error, "256 of 256 values wrong") && e.next == 512 && block_as_found() && !said[0]);
    CHECK(run(&e, LOSES_WRITES) == -1 && strstr(e.error, "second block, written by the GPU") && submissions == 1);
    CHECK(e.next == 512 && block_as_found());
    CHECK(run(&e, STALE_IN_2ND) == -1 && strstr(e.error, "second block, stale data in a new submission"));
    CHECK(submissions == 2 && e.next == 512 && block_as_found());
    // a submission that does not finish: the engine's own error stays, the block as found
    CHECK(run(&e, NEVER_ENDS) == -1 && !strcmp(e.error, "GPU did not finish") && e.next == 512 && block_as_found());
    // no room for the buffer in the first block
    e.next = sizeof(arena) - 512;
    CHECK(run(&e, GOOD) == -1 && strstr(e.error, "no memory") && submissions == 0 && block_as_found());
    e.next = 512;
    CHECK(run(&e, GOOD) == 0 && shape_errors == 0);
    CHECK(strlen("GPU self-test failed (second block, stale data in a new submission): 256 of 256 values wrong, "
                 "first [255] = -3.40282e+38, expected -3.40282e+38") < sizeof(e.error));
}

int main(int argc, char** argv) {
    marker_tests(argc > 1 ? argv[1] : ".");
    selftest_tests();
    printf("ext_try_test: %d checks, %d failed\n", checks, fails);
    return fails != 0;
}
