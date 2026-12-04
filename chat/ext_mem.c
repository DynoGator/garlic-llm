// The default bridge for a second block of direct memory (ext_mem.h): none. Weak, so that the console's bridge
// (ext_mem_ps4.c) takes its place; the host tests link this one.
#include "ext_mem.h"

#include <stddef.h>

__attribute__((weak)) void ext_mem_open(void** ext_addr, uint64_t* ext_size) {
    *ext_addr = NULL;
    *ext_size = 0;
}

__attribute__((weak)) void ext_mem_close(void* ext_addr, uint64_t ext_size) {
    (void)ext_addr;
    (void)ext_size;
}
