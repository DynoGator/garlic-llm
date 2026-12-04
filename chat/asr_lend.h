// The 27B's dictation on demand (chat/engine_asr27.inc): while the user dictates, the dictation takes memory of the
// engine's block that the model can do without for a moment. What is free anyway (the context cache's blocks the
// conversation has not reached, the block's tail), the MTP head's (the model answers without it) and, for the rest,
// the largest matrices at the start of the weights, which are read again from the file afterwards.
// Nothing here knows the engine: sizes and addresses only, tested on the PC (tests/asr_lend_test.c).
#ifndef ASR_LEND_H
#define ASR_LEND_H

#include <stdint.h>

typedef struct {
    uint64_t addr, size;
} LendHole;

typedef struct {
    uint64_t off, end, addr;   // the weights file's bytes off..end are at addr
} AsrPart;

#define ASR_PARTS 8
#define ASR27_FRAMES 382   // encoder frames of 80 ms: the 30 s a recording lasts at most, and the half second left out

// Where the weights file's byte `off` is (0: in no part).
static inline uint64_t asr_part_addr(const AsrPart* p, int n, uint64_t off) {
    for (int i = 0; i < n; i++)
        if (off >= p[i].off && off < p[i].end) return p[i].addr + (off - p[i].off);
    return 0;
}

// The context cache's blocks of 8192 positions the dictation may use: from the first one past `keep` positions (what
// the conversation and the kept states stand for) up to the block where the saved system prompt state (snap_floor) or
// the parked state (park_floor) begins; 0 for a state that is not there. Blocks *b0 .. *b1 - 1 (none: *b0 == *b1).
static inline void lend_blocks(uint32_t keep, uint32_t nblk, uint32_t snap_floor, uint32_t park_floor, uint32_t* b0,
                               uint32_t* b1) {
    *b0 = (keep + 8191) / 8192;
    *b1 = nblk;
    if (snap_floor && snap_floor / 8192 < *b1) *b1 = snap_floor / 8192;
    if (park_floor && park_floor / 8192 < *b1) *b1 = park_floor / 8192;
    if (*b0 > *b1) *b0 = *b1;
}

// The matrices to lend, of n tensors (addr 0: not in GPU memory): those of the largest size that lie in lo..hi, from
// the lowest address on, while each begins where the one before ends (in steps of 256 bytes, as gpu_place puts them).
// Their indices in idx (at most max), in the order of their addresses; how many.
static inline int lend_run(const uint64_t* addr, const uint64_t* size, int n, uint64_t lo, uint64_t hi, int* idx,
                           int max) {
    uint64_t big = 0, at = 0;
    for (int i = 0; i < n; i++)
        if (addr[i] >= lo && addr[i] < hi && size[i] > big) big = size[i];
    int k = 0;
    while (big && k < max) {
        int next = -1;
        for (int i = 0; i < n; i++) {
            if (size[i] != big || addr[i] < lo || addr[i] >= hi) continue;
            if (k ? addr[i] == at : (next < 0 || addr[i] < addr[next])) next = i;
        }
        if (next < 0) break;
        idx[k++] = next;
        at = (addr[next] + big + 255) & ~255ull;
    }
    return k;
}

// The dictation in the holes, taken in their order: its work memory (`work` bytes in one piece) at the start of the
// first hole with room for it, then the weights file's tensors (nt of them, in the file's order: bytes t_off[i] ..
// t_end[i]) in runs, one run a hole, each run read from the file in one piece (part[]: at most max_part). Returns the
// number of parts, or -1 when they do not all fit. *work_at: where the work memory goes.
static inline int asr_fit(const LendHole* hole, int nh, const uint64_t* t_off, const uint64_t* t_end, int nt,
                          uint64_t work, AsrPart* part, int max_part, uint64_t* work_at) {
    uint64_t cur[16], end[16];
    if (nh > 16) return -1;
    for (int h = 0; h < nh; h++) {
        cur[h] = (hole[h].addr + 4095) & ~4095ull;
        end[h] = hole[h].addr + hole[h].size;
        if (cur[h] > end[h]) cur[h] = end[h];
    }
    *work_at = 0;
    for (int h = 0; h < nh && !*work_at; h++)
        if (end[h] - cur[h] >= work) *work_at = cur[h], cur[h] = (cur[h] + work + 4095) & ~4095ull;
    if (!*work_at) return -1;
    int i = 0, np = 0;
    for (int h = 0; h < nh && i < nt; h++) {
        if (cur[h] >= end[h]) continue;
        uint64_t room = end[h] - cur[h];
        int j = i;
        while (j < nt && t_end[j] - t_off[i] <= room) j++;
        if (j == i) continue;
        if (np >= max_part) return -1;
        part[np].off = t_off[i], part[np].end = t_end[j - 1], part[np].addr = cur[h];
        np++, i = j;
    }
    return i == nt ? np : -1;
}

typedef struct {
    uint64_t base, size, next;    // the engine's block: its address, its bytes, its first free byte (an offset)
    uint64_t kv_all, tq_split;    // the context cache: its first block's address, the bytes of a block
    uint32_t nblk, keep, snap_floor, park_floor;   // as lend_blocks takes them
    int head;                     // the MTP head's memory ends where the free tail begins: it goes with it,
    uint64_t head_lo;             //   from this offset on
    uint64_t margin;              // bytes at the end of the block that stay as they are
} LendState;

typedef struct {
    LendHole hole[3];             // the free blocks of the cache, the tail (with the head's memory), the matrices
    int nh;
    int run[16], k;               // the matrices lent: indices into the model's tensors, in the order of their addresses
    AsrPart part[ASR_PARTS];
    int np;
    uint64_t work_at;
} LendPlan;

// What the dictation takes: the holes that cost nothing first, and as few matrices as it then still takes (the
// model's m tensors: m_addr, m_size; the dictation's as asr_fit takes them). 0, or -1 when it does not fit.
static inline int lend_plan(const LendState* s, const uint64_t* m_addr, const uint64_t* m_size, int m,
                            const uint64_t* t_off, const uint64_t* t_end, int nt, uint64_t work, LendPlan* p) {
    uint64_t top = s->base + s->size;
    uint32_t b0, b1;
    int nh = 0;
    lend_blocks(s->keep, s->nblk, s->snap_floor, s->park_floor, &b0, &b1);
    if (s->kv_all && s->tq_split && b1 > b0)
        p->hole[nh].addr = s->kv_all + b0 * s->tq_split, p->hole[nh].size = (b1 - b0) * s->tq_split, nh++;
    uint64_t lo = s->base + (s->head ? s->head_lo : ((s->next + 255) & ~255ull));
    if (top > lo + s->margin) p->hole[nh].addr = lo, p->hole[nh].size = top - s->margin - lo, nh++;
    int nrun = lend_run(m_addr, m_size, m, s->base, top, p->run, 16);
    for (int k = 0; k <= nrun; k++) {
        int n2 = nh;
        if (k) {
            p->hole[n2].addr = m_addr[p->run[0]];
            p->hole[n2].size = m_addr[p->run[k - 1]] + m_size[p->run[k - 1]] - m_addr[p->run[0]];
            n2++;
        }
        int np = asr_fit(p->hole, n2, t_off, t_end, nt, work, p->part, ASR_PARTS, &p->work_at);
        if (np > 0) {
            p->nh = n2, p->k = k, p->np = np;
            return 0;
        }
    }
    return -1;
}

#endif
