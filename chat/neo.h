// The PS4 Pro in Neo mode: what the engine takes and how it works there, apart so the PC tests can check it.
//   Memory: a Pro in Neo mode gives the program more direct memory than a base PS4 with the same declaration: 640 MiB
//   more with the one chat/mem/mem_param.c makes (extended memory 1 and 2; measured with the 27B's: 5760 MiB on a Pro,
//   5120 on a base PS4), 512 with none (1.20 and the 4B: 5120 in Neo mode, 4608 on a base PS4 or a Pro in its base
//   mode). The 9B and the 27B take NEO_EXTRA_MIB of it first, at start-up, as their second block (main.c,
//   ext_own_open), instead of the console's: the engine's own block is then the rest, 128 MiB more than on a base PS4
//   (without extended memory 1 it was 128 MiB less, and the 27B's MTP head did not fit). Otherwise the 9B and the 4B
//   look for all but NEO_EXTRA_MIB of it, and at least NEO_CAP_MIB, as since 1.20, so the rest stays free for the
//   system; but never less than a base PS4 gives the same program (the package with both models declares less flexible
//   memory, and its 9B's dictation weights are in GPU memory). The 27B takes it all, as on a base PS4: it keeps no
//   dictation weights of its own, and the Pro's prompt batches of 64 tokens need more room for their buffers.
//   GPU: the engine uses the Pro's 36 compute units (shader engines 2 and 3 too), prompt batches of 64 tokens, twice
//   the attention's waves and, in the 9B, 3 MTP drafts; unless the Pro mode is off in Settings (eng_neo_off), for a
//   cooler and quieter console: then 18 units, as on a base PS4. The memory stays the Neo mode's either way: the system
//   opened the program in it, and only the package says which mode that is.
#ifndef NEO_H
#define NEO_H

#include <stdint.h>

#define NEO_EXTRA_MIB 512ull
#define NEO_CAP_MIB 4736ull

// The MiB of direct memory the engine looks for (it takes what of them is free, less its margin)
static inline uint64_t neo_top_mib(uint64_t direct_mib, int neo_hw, int t27) {
    if (!neo_hw || t27) return direct_mib;
    uint64_t base = direct_mib > NEO_EXTRA_MIB ? direct_mib - NEO_EXTRA_MIB : 0;
    uint64_t cap = base > NEO_CAP_MIB ? base : NEO_CAP_MIB;
    return direct_mib < cap ? direct_mib : cap;
}

// Whether the engine works as on a PS4 Pro: the system opened the program in Neo mode and Settings left it on
static inline int neo_engine(int neo_hw, int off) { return neo_hw && !off; }

#endif
