// Host test of the second block of direct memory (chat/ext_mem.h, chat/gpu_blocks.h):
//  - the default bridge gives none (NULL, 0);
//  - gpu_place puts every tensor whole in one block, aligned, without overlaps, where `want` says, and leaves the blocks
//    as they were when one does not fit;
//  - the 27B's tensors (shapes of Ternary Bonsai 2.5 27B, t13 with 4-bit scales; at 1/1024 of their size) in a first
//    block from malloc and a second one from another malloc, as the console's bridge would hand it over: today's set
//    (no layer 14, 107 712 rows of lm_head) in the first block alone, and the whole model (64 layers, 248 070 rows)
//    with a second block of 320 to 512 MiB. Every tensor is filled with its own byte and read back.
// Build and run (from the repository's root):
//   zig cc -std=gnu99 -Wall -Wextra -g -O1 -I chat tests/ext_mem_test.c chat/ext_mem.c -o build/ext_mem_test.exe
//   && build/ext_mem_test.exe
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ext_mem.h"
#include "gpu_blocks.h"

static int checks, fails;
#define CHECK(c)                                                                \
    do {                                                                        \
        checks++;                                                               \
        if (!(c)) fails++, printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
    } while (0)

static uint32_t rnd = 7;
static uint32_t next_rand(void) { return rnd = rnd * 1664525u + 1013904223u; }

// Every tensor inside its block, aligned, in the block `want` asks for, none overlapping another
static int placed_well(const GpuBlock* b, int nb, const uint64_t* size, const uint8_t* want, const uint64_t* addr,
                       int n) {
    for (int i = 0; i < n; i++) {
        int in = -1;
        for (int k = 0; k < nb; k++)
            if (b[k].base && addr[i] >= (uint64_t)(uintptr_t)b[k].base &&
                addr[i] + size[i] <= (uint64_t)(uintptr_t)b[k].base + b[k].size)
                in = k;
        if (in < 0 || (addr[i] - (uint64_t)(uintptr_t)b[in].base) % 256 || (want && want[i] && want[i] != in + 1))
            return 0;
        for (int j = 0; j < i; j++)
            if (size[i] && size[j] && addr[i] < addr[j] + size[j] && addr[j] < addr[i] + size[i]) return 0;
    }
    return 1;
}

static void test_place(void) {
    static uint8_t m1[1 << 16], m2[1 << 14];
    for (int round = 0; round < 300; round++) {
        GpuBlock b[2] = {{m1, sizeof(m1), 0}, {round % 3 ? m2 : NULL, sizeof(m2), 0}};
        uint64_t size[40], addr[40];
        uint8_t want[40];
        int n = 1 + (int)(next_rand() % 40);
        uint64_t total = 0;
        for (int i = 0; i < n; i++) {
            size[i] = next_rand() % 6000;
            want[i] = next_rand() % 9 == 0 ? (uint8_t)(1 + next_rand() % 2) : 0;
            total += size[i] + 256;
        }
        uint64_t n1 = b[0].next, n2 = b[1].next;
        int r = gpu_place(b, 2, size, want, addr, n);
        if (r == 0) {
            CHECK(placed_well(b, 2, size, want, addr, n));
        } else {   // (not placed: the blocks as they were, and only when it could not be)
            CHECK(b[0].next == n1 && b[1].next == n2);
            int any = 0;
            for (int i = 0; i < n; i++) any |= addr[i] != 0;
            CHECK(!any);
            int forced2 = 0;
            for (int i = 0; i < n; i++) forced2 |= want[i] == 2;
            CHECK(total > sizeof(m1) || forced2);
        }
    }
    // the largest goes where it leaves the least room: a block just big enough takes it
    {
        GpuBlock b[2] = {{m1, sizeof(m1), 0}, {m2, 4096, 0}};
        uint64_t size[2] = {4000, 100}, addr[2];
        CHECK(gpu_place(b, 2, size, NULL, addr, 2) == 0 && addr[0] == (uint64_t)(uintptr_t)m2 &&
              addr[1] == (uint64_t)(uintptr_t)m1);
    }
    printf("gpu_place: 300 random sets, every tensor whole in one block\n");
}

// ---- the 27B ----------------------------------------------------------------------------------------------------

#define SCALE 1024   // (the sizes at 1/1024: MiB become KiB)

static uint64_t tern(uint64_t rows, uint64_t cols) {   // t13 (1.625 bits a weight) + 4-bit scales per 128 + srow
    return rows * cols * 13 / 64 + rows * cols / 128 / 2 + rows * 4 + 64;
}

// The tensors the engine reads into GPU memory: per layer its four matrices and the small ones (norms, conv, A, dt,
// alpha / beta), lm_head's rows. layer14: the layer R1 leaves out; rows: lm_head's.
static int model_27b(uint64_t* size, int layer14, uint64_t rows) {
    int n = 0;
    for (int l = 0; l < 64; l++) {
        if (l == 14 && !layer14) continue;
        int full = l % 4 == 3;
        size[n++] = tern(full ? 14336 : 16384, 5120);
        size[n++] = tern(5120, 6144);
        size[n++] = tern(34816, 5120);
        size[n++] = tern(5120, 17408);
        size[n++] = full ? 2 * 5120 * 4 + 2 * 256 * 4 : 2 * 5120 * 4 + 491904 + 10240 * 4 * 4 + 3 * 48 * 4 + 512;
    }
    size[n++] = tern(rows, 5120);
    size[n++] = 5120 * 4 + 28672;   // final norm, Hadamard signs
    return n;
}

// the first block's room for the weights: the block (5070 MiB, lean; 34 less when the second block brings the normal
// mode back) less what the engine lays out before them (KV cache, state, activations, commands: ~178 MiB at 16K, the
// console's figures of 1/12)
#define BLOCK1 5070
#define OTHER 178

static void test_27b(void) {
    static uint64_t size[400], addr[400];
    static const int ext[] = {0, 256, 320, 384, 448, 512};
    // at their own size, in blocks of addresses only (nothing written): which second block holds the whole model
    for (int e = 0; e < 6; e++) {
        int whole = ext[e] > 0;
        int n = model_27b(size, whole, whole ? 248070 : 107712);
        uint64_t total = 0;
        for (int i = 0; i < n; i++) total += size[i];
        GpuBlock b[2] = {{(uint8_t*)(uintptr_t)(1ull << 40), (uint64_t)(BLOCK1 - (whole ? 34 : 0) - OTHER) << 20, 0},
                         {ext[e] ? (uint8_t*)(uintptr_t)(1ull << 41) : NULL, (uint64_t)ext[e] << 20, 0}};
        int r = gpu_place(b, 2, size, NULL, addr, n), in2 = 0;
        for (int i = 0; !r && i < n; i++) in2 += addr[i] >= (1ull << 41);
        // (today's set in the first block alone; the whole model from 320 MiB on)
        if (ext[e] != 256) CHECK(r == 0 && placed_well(b, 2, size, NULL, addr, n));
        printf("second block %3d MiB: %d tensors, %.1f MiB, %s; %d in the second block (%.1f MiB left there), %.1f "
               "MiB left in the first\n", ext[e], n, total / 1048576.0, r ? "do not fit" : "placed", in2,
               r ? 0.0 : gpu_block_room(&b[1]) / 1048576.0, r ? 0.0 : gpu_block_room(&b[0]) / 1048576.0);
    }
    // at 1/1024 of their size, in two blocks from malloc: every tensor filled with its byte and read back
    for (int e = 0; e < 6; e += 3) {
        int whole = ext[e] > 0;
        int n = model_27b(size, whole, whole ? 248070 : 107712);
        for (int i = 0; i < n; i++) size[i] = (size[i] + SCALE - 1) / SCALE;
        // (256 bytes a tensor more in each block: at 1/1024 the alignment weighs 1024 times what it does)
        uint64_t room1 = ((uint64_t)(BLOCK1 - (whole ? 34 : 0) - OTHER) << 20) / SCALE + (uint64_t)n * 256;
        void* b2 = NULL;
        uint64_t s2 = 0;
        if (ext[e]) s2 = ((uint64_t)ext[e] << 20) / SCALE + (uint64_t)n * 256, b2 = malloc(s2);
        else ext_mem_open(&b2, &s2);   // (the default bridge: none)
        GpuBlock b[2] = {{malloc(room1), room1, 0}, {b2, s2, 0}};
        int ok = gpu_place(b, 2, size, NULL, addr, n) == 0 && placed_well(b, 2, size, NULL, addr, n), in2 = 0;
        for (int i = 0; ok && i < n; i++) memset((void*)(uintptr_t)addr[i], i & 255, size[i]);
        for (int i = 0; ok && i < n; i++) {
            const uint8_t* p = (const uint8_t*)(uintptr_t)addr[i];
            for (uint64_t k = 0; k < size[i]; k++) ok &= p[k] == (uint8_t)(i & 255);
            in2 += b2 && addr[i] >= (uint64_t)(uintptr_t)b2 && addr[i] < (uint64_t)(uintptr_t)b2 + s2;
        }
        CHECK(ok && (ext[e] ? in2 > 0 : in2 == 0));
        printf("in memory (1/%d): second block %d MiB, %d tensors written and read back, %d of them in the second "
               "block\n", SCALE, ext[e], n, in2);
        free(b[0].base), free(b2);
    }
}

int main(void) {
    void* a = (void*)1;
    uint64_t s = 1;
    ext_mem_open(&a, &s);
    CHECK(a == NULL && s == 0);
    ext_mem_close(a, s);
    test_place();
    test_27b();
    printf("%d checks, %d failed\n", checks, fails);
    return fails != 0;
}
