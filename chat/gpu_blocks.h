// Blocks of GPU memory and tensors placed in them, each tensor whole in one block: the engine's own block
// (reserve_garlic) and, when the console's side hands one over, a second one (ext_mem.h). Bump allocation in 256-byte
// steps, as engine.c's gpu_alloc.
#ifndef CHAT_GPU_BLOCKS_H
#define CHAT_GPU_BLOCKS_H

#include <stdint.h>

typedef struct {
    uint8_t* base;          // NULL: no block
    uint64_t size, next;    // its bytes, and the first free one
} GpuBlock;

static inline uint64_t gpu_block_room(const GpuBlock* b) {
    uint64_t off = (b->next + 255) & ~255ull;
    return b->base && off < b->size ? b->size - off : 0;
}

static inline uint64_t gpu_block_alloc(GpuBlock* b, uint64_t size) {
    uint64_t off = (b->next + 255) & ~255ull;
    if (!b->base || off > b->size || size > b->size - off) return 0;
    b->next = off + size;
    return (uint64_t)(uintptr_t)(b->base + off);
}

// Places n tensors (their sizes in bytes) in the blocks b[0..nb): the largest first, each in the block where it
// leaves the least room (best fit; the second block fills before the first one's tail). want[i] = k + 1: only in
// block k; 0 (or want NULL): any. addr[i] gets each one's address. Returns 0, or -1 when one does not fit: the blocks
// are then as they were and addr is all 0.
static inline int gpu_place(GpuBlock* b, int nb, const uint64_t* size, const uint8_t* want, uint64_t* addr, int n) {
    uint64_t next0[8];
    if (nb > 8) return -1;
    for (int k = 0; k < nb; k++) next0[k] = b[k].next;
    for (int i = 0; i < n; i++) addr[i] = 0;
    for (int placed = 0; placed < n; placed++) {
        int i = -1;   // the largest not placed yet (the first of equal ones)
        for (int j = 0; j < n; j++)
            if (!addr[j] && (i < 0 || size[j] > size[i])) i = j;
        int best = -1;
        uint64_t left = 0;
        for (int k = 0; k < nb; k++) {
            if (want && want[i] && want[i] != k + 1) continue;
            uint64_t room = gpu_block_room(&b[k]);
            if (room >= size[i] && (best < 0 || room - size[i] < left)) best = k, left = room - size[i];
        }
        if (best < 0 || !(addr[i] = gpu_block_alloc(&b[best], size[i] ? size[i] : 1))) {
            for (int k = 0; k < nb; k++) b[k].next = next0[k];
            for (int j = 0; j < n; j++) addr[j] = 0;
            return -1;
        }
    }
    return 0;
}

#endif
