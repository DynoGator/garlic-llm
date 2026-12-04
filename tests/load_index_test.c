// Host test of load_index (chat/engine_index.inc, included as engine.c includes it): model.idx checked before it is
// read. Each index is handed over in a buffer that ends right before a page that cannot be read, so any byte read
// past the index's end stops the test.
//
//   load_index_test IDX [IDX ...]   (chat/assets_27b/model.idx, chat/assets_9b/model.idx, chat/assets_4b/model.idx)
//     the index whole: loads;
//     cut at every length: fails with a message, nothing read past the end;
//     record and layer counts that do not fit the file or each other: fail;
//     every allocation failing in turn: fails with "out of memory";
//     the 27B's: where the extension ends, read from the index alone (engine_view.inc t27_idx_ext_end, what
//     engine_ext_ready asks before the app counts on a second block), whole and cut at every length; and a file's
//     size against it (t27_file_has).
// Build: zig cc -std=gnu99 -Wall -Wextra -g -O1 -I chat tests/load_index_test.c -o build/load_index_test.exe
#include <signal.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#ifdef _WIN32
#include <io.h>
#include <windows.h>
#else
#include <sys/mman.h>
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

// ---- what engine.c gives load_index ---------------------------------------------------------------------------------
static __attribute__((unused)) void say(const char* fmt, ...) { (void)fmt; }
static void fail(Engine* e, const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(e->error, sizeof(e->error), fmt, ap);
    va_end(ap);
}
const char* eng_model_dir;
static void weights_in(char* path, const char* dir) { (void)path, (void)dir; }
static void weights_locate(char* path) { (void)path; }
static uint32_t t27_act_mode(const char* s, size_t n) { return (void)s, (void)n, 0; }
static int t27_state_mode(const char* s, size_t n, int model) { return (void)s, (void)n, model; }
static int t27_kv_bits(const char* s, size_t n, uint32_t* kb, uint32_t* vb) { return (void)s, (void)n, (void)kb, (void)vb, 0; }

// The index: `idx_n` bytes that end where a page without access starts
#define GUARD_ROOM (1u << 20)
static uint8_t* guard;        // the first byte that cannot be read
static const uint8_t* idx;    // the bytes handed to load_index (guard - idx_n)
static size_t idx_n;
static volatile size_t now_len;

static void guard_init(void) {
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    size_t page = si.dwPageSize;
    uint8_t* p = VirtualAlloc(NULL, GUARD_ROOM + page, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    DWORD old;
    if (!p || !VirtualProtect(p + GUARD_ROOM, page, PAGE_NOACCESS, &old)) exit(3);
#else
    size_t page = (size_t)sysconf(_SC_PAGESIZE);
    uint8_t* p = mmap(NULL, GUARD_ROOM + page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED || mprotect(p + GUARD_ROOM, page, PROT_NONE)) exit(3);
#endif
    guard = p + GUARD_ROOM;
}
static void idx_set(const uint8_t* d, size_t n) {
    memcpy(guard - n, d, n);
    idx = guard - n, idx_n = n, now_len = n;
}
static uint8_t* read_file(const char* path, size_t* size) {
    size_t n = strlen(path);
    if (n < 9 || strcmp(path + n - 9, "model.idx")) return NULL;   // (the switches in /data: not there)
    *size = idx_n;
    return (uint8_t*)(uintptr_t)idx;
}
static void on_fault(int sig) {
    (void)sig;
    printf("FAIL: a read past the end of an index of %u bytes\n", (unsigned)now_len);
    fflush(stdout);
    _Exit(1);
}

// calloc that fails on its `fail_at`-th call (0: never); free that leaves the guarded buffer alone
static int calloc_n, fail_at;
static void* t_calloc(size_t a, size_t b) { return ++calloc_n == fail_at ? NULL : calloc(a, b); }
static void t_free(void* p) {
    if ((uint8_t*)p >= guard - GUARD_ROOM && (uint8_t*)p <= guard) return;
    free(p);
}
#define calloc t_calloc
#define free t_free

#include "engine_view.inc"
#include "engine_index.inc"

#undef calloc
#undef free

static Engine e;
static int load(void) {
    free(e.layer_base), free(e.t), free(e.whole_base);   // (what the load before left)
    memset(&e, 0, sizeof(e));
    calloc_n = 0;
    return load_index(&e, "x");
}
static int load_with(const uint8_t* d, size_t n) {
    idx_set(d, n);
    return load();
}

static uint8_t* slurp(const char* path, size_t* n) {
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
static void put32(uint8_t* d, size_t at, uint32_t v) { memcpy(d + at, &v, 4); }

static void one(const char* path) {
    size_t n;
    uint8_t* d = slurp(path, &n);
    CHECK(d && n >= 192 && n < GUARD_ROOM);
    if (!d || n < 192 || n >= GUARD_ROOM) return;
    // whole
    int r = load_with(d, n);
    CHECK(r == 0 && !e.error[0]);
    if (r) {
        printf("%s: %s\n", path, e.error);
        return;
    }
    int t27 = e.t27;
    uint32_t n_layers = e.n_layers, n_tensors = e.n_tensors, rec0 = t27 ? 256 : e.qwen35 ? 224 : 192, used = 2;
    for (uint32_t i = 0; i < n_layers; i++) used += (e.full_mask >> i & 1) ? 8 : e.gdn_n;
    uint32_t ext_recs = e.ext_recs, mtp_recs = e.mtp_recs;
    uint64_t ext_end = e.ext_off + e.ext_size;
    char wpath[129];
    memcpy(wpath, d + 52, 128), wpath[128] = 0;
    // cut at every length: a 27B index needs its tables too (the flags say they are there), the others their records
    size_t needed = t27 ? n : rec0 + (size_t)n_tensors * 36, bad = 0, loaded = 0;
    for (size_t len = 0; len < n; len++) {
        r = load_with(d, len);
        if (len < needed && !(r == -1 && e.error[0])) bad++;
        loaded += r == 0;
    }
    CHECK(bad == 0);
    CHECK(needed == n ? loaded == 0 : loaded == n - needed);
    // counts that do not fit
    uint8_t* c = malloc(n);
    static const uint32_t tensors[] = {0, 1, 0x7FFFFFFFu, 0xFFFFFFFFu}, layers[] = {0, 65, 0x40000000u, 0xFFFFFFFFu};
    int wrong = 0;
    for (int k = 0; k < 4; k++) {
        memcpy(c, d, n), put32(c, 188, tensors[k]);
        wrong += !(load_with(c, n) == -1 && e.error[0]);
        memcpy(c, d, n), put32(c, 4, layers[k]);
        wrong += !(load_with(c, n) == -1 && e.error[0]);
    }
    memcpy(c, d, n), put32(c, 188, used - 1);   // (fewer records than the layers take: the file itself is long enough)
    wrong += !(load_with(c, n) == -1 && e.error[0]);
    memcpy(c, d, n), put32(c, 188, n_tensors + 1);   // (one more than the file holds)
    wrong += !(load_with(c, n) == -1 && e.error[0]);
    CHECK(wrong == 0);
    free(c);
    // every allocation failing in turn
    int allocs = 0, oom_bad = 0;
    for (fail_at = 1;; fail_at++) {
        r = load_with(d, n);
        if (calloc_n < fail_at) break;   // (it never got to that one: all of them have failed once)
        allocs++;
        oom_bad += !(r == -1 && strstr(e.error, "out of memory"));
    }
    fail_at = 0;
    CHECK(r == 0 && oom_bad == 0 && allocs == (ext_recs ? 3 : 2));
    // the extension's end from the index alone
    char p[129] = "";
    uint64_t end = t27_idx_ext_end(d, n, p);
    if (ext_recs) {
        CHECK(end == ext_end && !strcmp(p, wpath));
        size_t ext_table = rec0 + (size_t)n_tensors * 36 + 48 + (size_t)ext_recs * 36, odd = 0;
        for (size_t len = 0; len < n; len++) {   // (cut: 0 until the extension's table is whole, then the same)
            idx_set(d, len);
            uint64_t got = t27_idx_ext_end(idx, len, p);
            odd += got != (len >= ext_table ? ext_end : 0);
        }
        CHECK(odd == 0);
    } else
        CHECK(end == 0);
    printf("%s: %u bytes, %u layers, %u records%s%s; whole it loads; cut at each of its %u lengths it fails (%u past "
           "the records load); wrong counts fail; %d allocations, each failing in turn\n",
           path, (unsigned)n, n_layers, n_tensors, ext_recs ? ", an extension" : "", mtp_recs ? ", an MTP head" : "",
           (unsigned)n, (unsigned)loaded, allocs);
    free(d);
}

// A file's size against a section's end (what tells a weights file with its extension from one without)
static void file_has(const char* dir) {
    char path[600];
    snprintf(path, sizeof(path), "%s/load_index_test.tmp", dir);
    FILE* f = fopen(path, "wb");
    CHECK(f != NULL);
    if (!f) return;
    static const char bytes[1000];
    fwrite(bytes, 1, sizeof(bytes), f);
    fclose(f);
    CHECK(t27_file_has(path, 0) && t27_file_has(path, 1000) && !t27_file_has(path, 1001));
    remove(path);
    CHECK(!t27_file_has(path, 0) && !t27_file_has(path, 1000));   // (no file: nothing is there)
}

int main(int argc, char** argv) {
    if (argc < 2) {
        printf("usage: load_index_test IDX [IDX ...] [--tmp=DIR]\n");
        return 2;
    }
    guard_init();
    signal(SIGSEGV, on_fault);
    const char* tmp = ".";
    for (int i = 1; i < argc; i++)
        if (!strncmp(argv[i], "--tmp=", 6)) tmp = argv[i] + 6;
        else one(argv[i]);
    file_has(tmp);
    printf("%d checks, %d failed\n", checks, fails);
    return fails != 0;
}
