/* The app's memory declaration (SceKernelMemParam), in builds made with build_chat.py --flex=N (the 9B's by default).
   OpenOrbis' crt1.o points _sceProcessParam->mem_param (+0x40) at a struct of nulls, so the kernel gives the defaults:
   448 MiB of flexible memory (the system RAM where malloc lives) and no extended memory, which leaves 4608 MiB of
   direct memory on a base PS4. build_chat.py points that pointer at this struct before create-fself (patch_mem_param).
   Extended memory 2 gives back the 128 MiB that a program built for an SDK older than 5.00 loses on a base PS4, and the
   direct memory is then 5248 - (FLEX_MIB + 64) MiB there: 4736 with 448 of flexible memory, the same as before.
   Measured on a base PS4 (11.52) with 256 and 64 MiB of flexible memory: 4928 and 5120 MiB of direct memory.
   Extended memory 1 gives back the 256 MiB that a PS4 Pro in Neo mode keeps from a program without it: there the
   direct memory is then 5888 - (FLEX_MIB + 64) MiB. Measured with 64 MiB of flexible memory on a PS4 Pro (9.00):
   5760 MiB with it, 5504 without; on a base PS4 it changes nothing (5120 either way).
   Only the installed package's eboot.bin counts: a program started from another one keeps that one's memory. */
typedef unsigned long long u64;
#ifndef FLEX_MIB
#error "FLEX_MIB (MiB of flexible memory) comes from build_chat.py --flex"
#endif
static const u64 garlic_flexible_size = (u64)FLEX_MIB << 20;   /* bytes; the kernel adds its own 64 MiB */
static const unsigned char garlic_extended_memory_1 = 1;        /* extended_memory_1: the PS4 Pro's 256 MiB */
static const unsigned char garlic_extended_memory = 1;          /* extended_memory_2 */
struct garlic_mem_param {
    u64 size;                                   /* 0x30 */
    const void* extended_page_table;
    const u64* flexible_memory_size;
    const unsigned char* extended_memory_1;
    const void* extended_gpu_page_table;
    const unsigned char* extended_memory_2;
};
__attribute__((used, visibility("default")))
const struct garlic_mem_param garlic_mem_param = {
    sizeof(struct garlic_mem_param), 0, &garlic_flexible_size, &garlic_extended_memory_1, 0, &garlic_extended_memory,
};
