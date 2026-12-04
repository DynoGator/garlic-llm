// A second block of direct memory for the 27B, handed over by the console's side: ext_mem_open at start-up gives its
// address and size (NULL, 0: none), ext_mem_close gives it back. The GPU can use it; it is separate from the engine's
// own block (reserve_garlic), not contiguous with it, so every tensor lies whole in one block or the other
// (gpu_blocks.h). ext_mem_ps4.c defines them for the console; ext_mem.c holds weak defaults that give none, which the
// host tests link.
// (The PS4 ends an app without returning from main: ext_mem_close runs from atexit when the program exits by itself,
// not when the system closes it; the system takes the app's memory back then.)
#ifndef CHAT_EXT_MEM_H
#define CHAT_EXT_MEM_H

#include <stdint.h>

void ext_mem_open(void** ext_addr, uint64_t* ext_size);
void ext_mem_close(void* ext_addr, uint64_t ext_size);

#endif
