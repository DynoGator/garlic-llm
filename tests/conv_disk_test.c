// Host test of chat/conv_disk.c, the conversation on the disk, with a mock model whose attention cache and state
// follow from the ids read (as the real ones do), so that anything read back from the wrong place, or from a file
// that is not whole, is seen:
//  - a conversation kept, found by a prompt that begins with it, and read back byte by byte; a turn more only adds to
//    the cache file; two conversations in two slots, and the least recently used one leaving for a third;
//  - the quota: all the files together never pass it, a conversation larger than it is not kept, and one that grows
//    past it stays as it was; the free space of the disk, and the bytes that must stay free;
//  - files made with another model, cache shape or version of the app are removed when the store is opened;
//  - a byte changed anywhere (ids, state, cache, headers), or a file cut short, is never read as good;
//  - the power going off at every call that writes, and in the middle of every write, while a conversation is kept,
//    grows by a turn or takes another one's slot: after the next start every slot holds a whole conversation that was
//    kept before or the whole new one, and the slot that was not being written is untouched.
// Build and run (from the repository's root):
//   zig cc -std=gnu99 -Wall -Wextra -g -O1 -fsanitize=undefined -I chat tests/conv_disk_test.c -o
//   build/conv_disk_test.exe && build/conv_disk_test.exe build
// The argument is a scratch folder for the files (a few hundred KiB, removed at the end).
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CONV_TEST
#define CONV_BUF 1000   // (small, so that a file is many writes)
#include "../chat/conv_disk.c"

static int checks, fails;
#define CHECK(c)                                                                \
    do {                                                                        \
        checks++;                                                               \
        if (!(c)) fails++, printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
    } while (0)

// ---- the power, and the disk's free space -------------------------------------------------------------------------
static int ops, cut_at = -1, cut_half, power_off;   // calls that write so far; the one the power goes at (-1: never)
static int64_t disk_free = -1;
static uint64_t wrote;   // bytes written

static int conv_test_cut(int n) {
    if (power_off) return 0;
    if (ops++ == cut_at) {
        power_off = 1;
        return n > 1 && cut_half ? n / 2 : 0;   // (a write: half of it reached the disk)
    }
    if (n > 1) wrote += (uint64_t)n;
    return n;
}
static int64_t conv_test_free(const char* dir) {
    (void)dir;
    return disk_free;
}

// ---- the mock model -----------------------------------------------------------------------------------------------
// Conversation c is a list of ids; those with the same `stem` share their first STEM ids. The cache of a position is
// 12 bytes that follow from every id up to it (8 in one array, 4 in another: two runs per range), the state 300 bytes
// that follow from every id read.
#define PER_POS 12
#define STATE 300
#define MAXPOS 6000
#define STEM 700
static uint32_t ids[MAXPOS];
static uint8_t kv_a[MAXPOS][8], kv_b[MAXPOS][4], state[STATE];
static uint8_t want_a[MAXPOS][8], want_b[MAXPOS][4], want_state[STATE];

static uint32_t mix(uint32_t h, uint32_t v) {
    h ^= v + 0x9e3779b9u + (h << 6) + (h >> 2);
    return h * 0x85ebca6bu;
}
static void conv_ids(int c, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) ids[i] = i < STEM ? mix(c / 10, i) % 50000 : mix(c + 1000, i) % 50000;
}
// The model's memory after reading the first n ids of conversation c, into (a, b, st)
static void model(int c, uint32_t n, uint8_t a[][8], uint8_t b[][4], uint8_t* st) {
    uint32_t h = 17;
    conv_ids(c, n);
    for (uint32_t p = 0; p < n; p++) {
        h = mix(h, ids[p]);
        for (int k = 0; k < 8; k++) a[p][k] = (uint8_t)(mix(h, k) >> 9);
        for (int k = 0; k < 4; k++) b[p][k] = (uint8_t)(mix(h, 100 + k) >> 7);
    }
    for (int k = 0; k < STATE; k++) st[k] = (uint8_t)(mix(h, 500 + k) >> 11);
}
static int runs_calls, runs_fail_at;
static int runs(void* user, uint32_t pos0, uint32_t n, ConvRunFn run, void* io) {
    (void)user;
    if (runs_fail_at && ++runs_calls == runs_fail_at) return -1;
    if (pos0 + n > MAXPOS) return -1;
    return run(io, kv_a[pos0], (uint64_t)n * 8) || run(io, kv_b[pos0], (uint64_t)n * 4);
}

static char prefix[400];
static ConvSig sig0;
static Conv cv;
#define MiB (1ull << 20)

static void start(int slots, uint64_t quota) { conv_open(&cv, prefix, slots, quota, 0, &sig0); }
static int keep(int c, uint32_t n) {
    model(c, n, kv_a, kv_b, state);
    return conv_save(&cv, ids, n, state, runs, NULL);
}
// A prompt of conversation c (n ids) asks: the slot found and where it goes on from; the memory is wiped, the slot
// read, and compared with what the model would hold there. Returns the position (0: nothing found), -1: a bad read.
static int ask(int c, uint32_t n, uint32_t max) {
    uint32_t at;
    conv_ids(c, n);
    int s = conv_find(&cv, ids, n, max, &at);
    if (s < 0) return 0;
    memset(kv_a, 0xEE, sizeof(kv_a)), memset(kv_b, 0xEE, sizeof(kv_b)), memset(state, 0xEE, sizeof(state));
    if (conv_load(&cv, s, state, runs, NULL)) return -1;
    model(c, at, want_a, want_b, want_state);
    int same = !memcmp(kv_a, want_a, (size_t)at * 8) && !memcmp(kv_b, want_b, (size_t)at * 4) &&
               !memcmp(state, want_state, STATE);
    CHECK(same);
    CHECK(kv_a[at][0] == 0xEE && kv_b[at][0] == 0xEE);   // (nothing past the point)
    return same ? (int)at : -1;
}
static long file_size(const char* ext, int slot) {
    char p[512];
    if (slot < 0) snprintf(p, sizeof(p), "%s.%s", prefix, ext);
    else snprintf(p, sizeof(p), "%s%d.%s", prefix, slot, ext);
    FILE* f = fopen(p, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fclose(f);
    return n;
}
static uint64_t files_bytes(void) {
    uint64_t n = 0;
    for (int s = 0; s < CONV_SLOTS_MAX; s++) {
        long a = file_size("pt", s), b = file_size("kv", s), t = file_size("pt.tmp", s);
        n += (uint64_t)(a > 0 ? a : 0) + (uint64_t)(b > 0 ? b : 0) + (uint64_t)(t > 0 ? t : 0);
    }
    return n;
}
static void wipe(void) {
    char p[512];
    for (int s = 0; s < CONV_SLOTS_MAX; s++) {
        snprintf(p, sizeof(p), "%s%d.pt", prefix, s), remove(p);
        snprintf(p, sizeof(p), "%s%d.kv", prefix, s), remove(p);
        snprintf(p, sizeof(p), "%s%d.pt.tmp", prefix, s), remove(p);
    }
    snprintf(p, sizeof(p), "%s.use", prefix), remove(p);
    snprintf(p, sizeof(p), "%s.use.tmp", prefix), remove(p);
    cut_at = -1, power_off = 0, disk_free = -1, runs_fail_at = 0;
}
static void flip(const char* ext, int slot, long at) {   // one byte of a file changed (at < 0: from the end)
    char p[512];
    snprintf(p, sizeof(p), "%s%d.%s", prefix, slot, ext);
    FILE* f = fopen(p, "r+b");
    if (!f) return;
    fseek(f, at, at < 0 ? SEEK_END : SEEK_SET);
    int ch = fgetc(f);
    fseek(f, at, at < 0 ? SEEK_END : SEEK_SET);
    fputc(ch ^ 0x40, f);
    fclose(f);
}
static void chop(const char* ext, int slot, long keep_bytes) {   // a file cut short
    char p[512];
    snprintf(p, sizeof(p), "%s%d.%s", prefix, slot, ext);
    FILE* f = fopen(p, "rb");
    if (!f) return;
    uint8_t* d = malloc((size_t)keep_bytes);
    size_t got = fread(d, 1, (size_t)keep_bytes, f);
    fclose(f);
    f = fopen(p, "wb");
    fwrite(d, 1, got, f);
    fclose(f);
    free(d);
}

// ---- the tests ----------------------------------------------------------------------------------------------------
static void test_crc(void) {
    CHECK(conv_crc32(0, "123456789", 9) == 0xCBF43926u);
    CHECK(conv_crc32(conv_crc32(0, "1234", 4), "56789", 5) == 0xCBF43926u);   // (in parts)
    CHECK(conv_crc32(0, "", 0) == 0);
}

static void test_keep_find_extend(void) {
    wipe();
    start(2, 8 * MiB);
    CHECK(ask(10, 3000, 3000) == 0);       // nothing kept yet
    CHECK(keep(10, 2500) == 0);
    CHECK(cv.slot[0].used && cv.slot[0].n == 2500);
    CHECK(file_size("pt", 0) == 256 + 4 * 2500 + STATE);
    CHECK(file_size("kv", 0) == 64 + 2500 * PER_POS + 3 * 16);   // (three pieces: 1024, 1024, 452)
    CHECK(file_size("pt.tmp", 0) < 0);
    CHECK(conv_bytes(&cv) == files_bytes());
    CHECK(ask(10, 3000, 3000) == 2500);    // the same conversation, a turn longer: goes on from the point kept
    CHECK(ask(10, 2500, 2500) == 2500);    // exactly the ids kept
    CHECK(ask(10, 3000, 2499) == 0);       // the prompt's own point of return comes before the one kept
    CHECK(ask(10, 2400, 2400) == 0);       // a prompt shorter than what is kept
    CHECK(ask(11, 3000, 3000) == 0);       // another conversation with the same instructions (the first 700 ids)
    CHECK(ask(20, 3000, 3000) == 0);       // another conversation altogether
    CHECK(keep(10, 2500) == 1);            // kept already: nothing written
    // a turn more: the cache file only grows, by the new positions
    uint64_t w0 = wrote;
    CHECK(keep(10, 3300) == 0);
    CHECK(wrote - w0 == 800 * PER_POS + 16 + 256 + 4 * 3300 + STATE + 256 + CONV_SLOTS_MAX * 0);
    CHECK(file_size("kv", 0) == 64 + 3300 * PER_POS + 4 * 16);
    CHECK(file_size("pt", 0) == 256 + 4 * 3300 + STATE);
    CHECK(cv.slot[0].n == 3300 && !cv.slot[1].used);
    CHECK(ask(10, 3400, 3400) == 3300);
    CHECK(ask(10, 3400, 3000) == 0);       // (one point per conversation: the older one is gone)
    // the app starts again: the same answers
    start(2, 8 * MiB);
    CHECK(cv.removed == 0 && cv.slot[0].used && cv.slot[0].n == 3300);
    CHECK(ask(10, 3400, 3400) == 3300);
    CHECK(conv_bytes(&cv) == files_bytes());
}

static void test_two_slots(void) {
    wipe();
    start(2, 8 * MiB);
    CHECK(keep(10, 2000) == 0);
    CHECK(keep(20, 1500) == 0);            // another conversation: the second slot
    CHECK(cv.slot[0].n == 2000 && cv.slot[1].n == 1500);
    CHECK(ask(10, 2100, 2100) == 2000);
    CHECK(ask(20, 1600, 1600) == 1500);
    CHECK(ask(10, 2100, 2100) == 2000);    // (the first one used last)
    CHECK(keep(30, 1800) == 0);            // a third: the least recently used one (20) leaves
    CHECK(ask(20, 1600, 1600) == 0);
    CHECK(ask(30, 1900, 1900) == 1800);
    CHECK(ask(10, 2100, 2100) == 2000);
    start(2, 8 * MiB);                     // the order of use is kept across a start: 30 is now the older one
    CHECK(keep(40, 1000) == 0);
    CHECK(ask(30, 1900, 1900) == 0);
    CHECK(ask(10, 2100, 2100) == 2000);
    CHECK(ask(40, 1100, 1100) == 1000);
    // the same instructions, two conversations: each in its slot, each found by its own prompt
    wipe();
    start(2, 8 * MiB);
    CHECK(keep(10, 2000) == 0 && keep(11, 2200) == 0);
    CHECK(ask(10, 2300, 2300) == 2000 && ask(11, 2300, 2300) == 2200);
    // fewer slots asked for: the files of the others are removed
    start(1, 8 * MiB);
    CHECK(cv.removed == 1 && cv.slot[0].used && !cv.slot[1].used);
    CHECK(file_size("pt", 1) < 0 && file_size("kv", 1) < 0);
    CHECK(conv_bytes(&cv) == files_bytes());
    CHECK(keep(20, 900) == 0);             // one slot: the new conversation takes it
    CHECK(ask(10, 2300, 2300) == 0 && ask(20, 950, 950) == 900);
}

static uint64_t size_of(uint32_t n) {   // a conversation of n positions kept in one go
    return 256 + 4ull * n + STATE + 64 + (uint64_t)n * PER_POS + (uint64_t)((n + CONV_CHUNK - 1) / CONV_CHUNK) * 16;
}

static void test_quota(void) {
    wipe();
    uint64_t q = size_of(2000) + size_of(1500) + 100;
    start(2, q);
    CHECK(keep(10, 2000) == 0 && keep(20, 1500) == 0);
    CHECK(files_bytes() <= q && conv_bytes(&cv) == files_bytes());
    CHECK(keep(30, 5000) == -1);           // larger than the whole quota: not kept, the others stand
    CHECK(strstr(cv.note, "quota") != NULL);
    CHECK(ask(10, 2100, 2100) == 2000 && ask(20, 1600, 1600) == 1500);
    CHECK(files_bytes() <= q);
    CHECK(keep(20, 1900) == 0);            // 20 grows: both no longer fit, so the other one (10) leaves
    CHECK(files_bytes() <= q && conv_bytes(&cv) == files_bytes());
    CHECK(ask(10, 2100, 2100) == 0 && ask(20, 2000, 2000) == 1900);
    CHECK(keep(20, 5500) == -1);           // it grows past the quota by itself: it stays as it was
    CHECK(ask(20, 5600, 5600) == 1900);
    CHECK(keep(10, 2000) == 0);            // 10 again, and a third one that fits only alone with the smaller of them
    CHECK(keep(30, 1700) == 0);
    CHECK(files_bytes() <= q);
    // a smaller quota at the next start: the least recently used ones leave until the rest fits
    start(2, size_of(1700) + 10);
    CHECK(files_bytes() <= size_of(1700) + 10 && conv_bytes(&cv) == files_bytes());
    CHECK(ask(30, 1800, 1800) == 1700);
    // the disk's free space: what is written now must leave `reserve` bytes free
    wipe();
    conv_open(&cv, prefix, 2, 8 * MiB, 50000, &sig0);
    disk_free = 50000 + (int64_t)size_of(1000) - 1;
    CHECK(keep(10, 1000) == -1 && strstr(cv.note, "free") != NULL);
    CHECK(files_bytes() == 0);
    disk_free += 1;
    CHECK(keep(10, 1000) == 0);
    disk_free = 50000 + 300 * PER_POS + 16 + 256 + 4 * 1300 + STATE - 1;   // (a turn more: only the new part)
    CHECK(keep(10, 1300) == -1);
    CHECK(ask(10, 1400, 1400) == 1000);    // (what was kept stands)
    disk_free += 1;
    CHECK(keep(10, 1300) == 0 && ask(10, 1400, 1400) == 1300);
    disk_free = 50000 + 10;                // a new conversation with a full disk: the one that leaves frees its bytes
    conv_open(&cv, prefix, 1, 8 * MiB, 50000, &sig0);
    CHECK(keep(20, 900) == 0 && ask(20, 950, 950) == 900);
    disk_free = 0;                         // no room at all, and nothing leaves: not kept, nothing lost
    CHECK(keep(20, 1200) == -1 && ask(20, 1300, 1300) == 900);
    disk_free = -1;                        // the system does not say how much is free: kept (a failed write is safe)
    CHECK(keep(20, 1200) == 0);
}

static void test_signature(void) {
    for (int what = 0; what < 7; what++) {
        wipe();
        start(2, 8 * MiB);
        CHECK(keep(10, 1500) == 0 && keep(20, 1200) == 0);
        ConvSig s = sig0;
        if (what == 0) s.idx_hash ^= 1;                       // other weights: the model's index changed
        if (what == 1) s.weights_bytes += 4096;               // the weights file changed
        if (what == 2) s.weights_time += 60;
        if (what == 3) snprintf(s.app, sizeof(s.app), "9.99");   // another version of the app
        if (what == 4) s.kv_kbits = 3;                        // another cache
        if (what == 5) s.format = CONV_FORMAT + 1;            // another format of these files
        if (what == 6) s.weights_hash ^= 1ull << 40;          // other weights of the same size and time
        conv_open(&cv, prefix, 2, 8 * MiB, 0, &s);
        CHECK(cv.removed == 2 && !cv.slot[0].used && !cv.slot[1].used);
        CHECK(files_bytes() == 0);
        conv_ids(10, 1600);
        uint32_t at;
        CHECK(conv_find(&cv, ids, 1600, 1600, &at) < 0);
        model(10, 1500, kv_a, kv_b, state);                   // and the new one keeps its own
        CHECK(conv_save(&cv, ids, 1500, state, runs, NULL) == 0);
        CHECK(conv_find(&cv, ids, 1600, 1600, &at) == 0 && at == 1500);
    }
}

static void test_damage(void) {
    static const struct {
        const char* ext;
        long at;
        int found;   // whether the prompt still finds the slot before reading it
        int stays;   // whether the slot stays (as another conversation's, never found by this one)
    } hit[] = {
        {"pt", 3, 0, 0},                        // the point of return's header
        {"pt", 200, 0, 0},
        {"pt", 256 + 4 * 700, 0, 1},            // an id: no longer this conversation's ids
        {"pt", 256 + 4 * 1500 + 10, 1, 0},      // the state
        {"pt", -1, 1, 0},
        {"kv", 5, 1, 0},                        // the cache file's header
        {"kv", 20, 1, 0},                       // its number
        {"kv", 64 + 2, 1, 0},                   // a piece's header
        {"kv", 64 + 12 + 4000, 1, 0},           // a piece's data
        {"kv", 64 + 12 + 1024 * PER_POS, 1, 0}, // a piece's checksum
        {"kv", -3, 1, 0},
    };
    for (unsigned i = 0; i < sizeof(hit) / sizeof(hit[0]); i++) {
        wipe();
        start(2, 8 * MiB);
        CHECK(keep(10, 1500) == 0 && keep(20, 1200) == 0);
        flip(hit[i].ext, 0, hit[i].at);
        int r = ask(10, 1600, 1600);
        CHECK(r == (hit[i].found ? -1 : 0));         // never read as good
        if (!hit[i].stays) CHECK(!cv.slot[0].used && file_size("pt", 0) < 0 && file_size("kv", 0) < 0);   // and removed
        CHECK(ask(20, 1300, 1300) == 1200);          // the other slot is whole
        CHECK(keep(10, 1500) == 0 && ask(10, 1600, 1600) == 1500);
    }
    for (int i = 0; i < 4; i++) {   // files cut short, seen when the store is opened
        wipe();
        start(2, 8 * MiB);
        CHECK(keep(10, 1500) == 0 && keep(20, 1200) == 0);
        if (i == 0) chop("pt", 0, 100);
        if (i == 1) chop("pt", 0, 256 + 4 * 1500 + STATE - 1);
        if (i == 2) chop("kv", 0, 64 + 1500 * PER_POS);
        if (i == 3) chop("kv", 0, 0);
        start(2, 8 * MiB);
        CHECK(cv.removed == 1 && !cv.slot[0].used && files_bytes() == conv_bytes(&cv));
        CHECK(ask(10, 1600, 1600) == 0 && ask(20, 1300, 1300) == 1200);
    }
    // a point of return beside another conversation's cache file (a pair half replaced, both files whole): the
    // number they share is not the same, so the pair is removed and never read
    wipe();
    start(2, 8 * MiB);
    CHECK(keep(10, 1500) == 0 && keep(20, 1500) == 0);
    {
        char a[512], b[512];
        snprintf(a, sizeof(a), "%s1.kv", prefix), snprintf(b, sizeof(b), "%s0.kv", prefix);
        FILE* f = fopen(a, "rb");
        long n = file_size("kv", 1);
        uint8_t* d = malloc((size_t)n);
        CHECK(f && fread(d, 1, (size_t)n, f) == (size_t)n);
        fclose(f);
        f = fopen(b, "wb");
        fwrite(d, 1, (size_t)n, f);
        fclose(f);
        free(d);
    }
    CHECK(ask(10, 1600, 1600) == -1 && !cv.slot[0].used);   // (seen when it is read)
    CHECK(keep(10, 1500) == 0);
    {
        char a[512], b[512];
        snprintf(a, sizeof(a), "%s1.kv", prefix), snprintf(b, sizeof(b), "%s0.kv", prefix);
        FILE* f = fopen(a, "rb");
        long n = file_size("kv", 1);
        uint8_t* d = malloc((size_t)n);
        CHECK(f && fread(d, 1, (size_t)n, f) == (size_t)n);
        fclose(f);
        f = fopen(b, "wb");
        fwrite(d, 1, (size_t)n, f);
        fclose(f);
        free(d);
    }
    start(2, 8 * MiB);                                       // (or when the store is opened)
    CHECK(cv.removed == 1 && !cv.slot[0].used && ask(10, 1600, 1600) == 0 && ask(20, 1600, 1600) == 1500);
    // the cache's memory cannot be given (the engine says no): not kept, and what was there stands
    wipe();
    start(2, 8 * MiB);
    CHECK(keep(10, 1500) == 0);
    runs_calls = 0, runs_fail_at = 1;
    CHECK(keep(10, 1900) == -1);
    runs_calls = 0, runs_fail_at = 2;
    CHECK(keep(20, 1900) == -1);
    runs_fail_at = 0;
    CHECK(file_size("pt.tmp", 0) < 0 && file_size("pt.tmp", 1) < 0 && file_size("kv", 1) < 0);
    CHECK(ask(10, 2000, 2000) == 1500);
    CHECK(conv_bytes(&cv) == files_bytes());
}

// The power goes at every call that writes (and inside every write) of one conv_save; after each, the next start
// must find only whole conversations. `before`: what is kept beforehand, (conversation, positions) per slot; the
// save is (c, n). `may`: the conversations (and positions) each slot may hold afterwards.
typedef struct {
    int c;
    uint32_t n;
} Kept;
static void cuts(const Kept* before, int n_before, Kept save, const Kept* may, int n_may, int untouched) {
    uint64_t q = 8 * MiB;
    int total = 0, olds = 0, news = 0;
    for (int half = 0; half <= 1; half++)
        for (int k = 0;; k++) {
            wipe();
            start(2, q);
            for (int i = 0; i < n_before; i++) CHECK(keep(before[i].c, before[i].n) == 0);
            if (n_before == 2)   // (slot 0 is the older one)
                CHECK(ask(before[1].c, before[1].n, before[1].n) == (int)before[1].n);
            ops = 0, cut_at = k, cut_half = half;
            int r = keep(save.c, save.n);
            int went_off = power_off;
            if (!went_off) total = ops;
            cut_at = -1, power_off = 0;
            start(2, q);   // the next start
            CHECK(conv_bytes(&cv) == files_bytes());   // (nothing left over: no .tmp, no file without its pair)
            int found_new = 0;
            for (int s = 0; s < 2; s++) {
                if (!cv.slot[s].used) continue;
                int ok = 0;
                for (int i = 0; i < n_may; i++) {
                    if (cv.slot[s].n != may[i].n) continue;
                    conv_ids(may[i].c, may[i].n);
                    uint32_t at;
                    if (conv_find(&cv, ids, may[i].n, may[i].n, &at) != s && at != may[i].n) continue;
                    if (ask(may[i].c, may[i].n, may[i].n) == (int)may[i].n) ok = 1;
                    if (ok && may[i].c == save.c && may[i].n == save.n) found_new = 1;
                    if (ok) break;
                }
                CHECK(ok);   // a whole conversation, one that was kept before or the new one
            }
            if (untouched >= 0)   // the conversation in the other slot: always there
                CHECK(ask(before[untouched].c, before[untouched].n, before[untouched].n) == (int)before[untouched].n);
            if (found_new) news++;
            else olds++;
            CHECK(r == 0 ? found_new : went_off);   // (said to be kept: it is. Not kept: only when the power went)
            if (!went_off) break;
        }
    CHECK(total >= 8 && olds >= total && news >= 2);   // (cuts before the end leave the old; the last ones, the new)
}

static void test_power(void) {
    // a first conversation into an empty store
    cuts(NULL, 0, (Kept){10, 2300}, (Kept[]){{10, 2300}}, 1, -1);
    // a turn more of a conversation already kept: the old point or the new one
    cuts((Kept[]){{10, 1500}}, 1, (Kept){10, 2600}, (Kept[]){{10, 1500}, {10, 2600}}, 2, -1);
    // the same with another conversation in the other slot
    cuts((Kept[]){{20, 1100}, {10, 1500}}, 2, (Kept){10, 2600}, (Kept[]){{10, 1500}, {10, 2600}, {20, 1100}}, 3, 0);
    // a third conversation takes the older one's slot: the newer one is never touched
    cuts((Kept[]){{20, 1100}, {10, 1500}}, 2, (Kept){30, 2100}, (Kept[]){{20, 1100}, {10, 1500}, {30, 2100}}, 3, 1);
    // a cut left pieces past the end of the cache file; the next turn writes over them and the file is as long as
    // it counts
    wipe();
    start(2, 8 * MiB);
    CHECK(keep(10, 1500) == 0);
    ops = 0, cut_at = 9, cut_half = 1;
    CHECK(keep(10, 4000) == -1);
    cut_at = -1, power_off = 0;
    CHECK(file_size("kv", 0) > 64 + 1500 * PER_POS + 2 * 16);
    start(2, 8 * MiB);
    CHECK(ask(10, 4100, 4100) == 1500);
    CHECK(keep(10, 1800) == 0);
    CHECK(file_size("kv", 0) == 64 + 1800 * PER_POS + 3 * 16 && conv_bytes(&cv) == files_bytes());
    CHECK(ask(10, 4100, 4100) == 1800);
}

int main(int argc, char** argv) {
    snprintf(prefix, sizeof(prefix), "%s/conv_disk_test_", argc > 1 ? argv[1] : ".");
    sig0 = (ConvSig){.format = CONV_FORMAT, .per_pos = PER_POS, .state_bytes = STATE, .idx_bytes = 4096, .kv_kbits = 4,
                     .kv_vbits = 4, .n_kv = 4, .head_dim = 256, .n_layers = 32, .block = 8192, .state_mode = 32,
                     .idx_hash = 0x1234567890abcdefull, .full_mask = 0x88888888, .weights_bytes = 5ull << 30,
                     .weights_time = 1700000000, .weights_hash = 0xfeedfacecafebeefull, .app = "1.21"};
    test_crc();
    test_keep_find_extend();
    test_two_slots();
    test_quota();
    test_signature();
    test_damage();
    test_power();
    wipe();
    printf("%d checks, %d failed\n", checks, fails);
    return fails != 0;
}
