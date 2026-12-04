// A study: the 27B's ternary product for more than three tokens a dispatch (tern.h TERN_MVN), next to the kernels
// the engine uses today for 1, 2 and 3 (pc/tern_lotes.py compiles this, counts and runs it in the emulator).
// Names: tmv_t13_n<tokens>_w<waves>_r<rows a lane>_c<blocks a chunk>_s4.
#include "tern.h"

// today's (the engine's choice for fmt 20 with int8 activations)
TERN_MVSX(tmv_t13_n1_w8_r1_x_s4, 13, 81, 1, 8, 1, 0, 1, 4)
TERN_MVSX(tmv_t13_n2_w8_r1_x_s4, 13, 81, 2, 8, 1, 0, 1, 4)
TERN_MVSX(tmv_t13_n3_w8_r1_x_s4, 13, 81, 3, 8, 1, 0, 1, 4)

// the same scheme by pairs of tokens
TERN_MVN(tmv_t13_n2_w8_r1_c2_s4, 81, 2, 8, 1, 2, 4)
TERN_MVN(tmv_t13_n4_w8_r1_c2_s4, 81, 4, 8, 1, 2, 4)
TERN_MVN(tmv_t13_n4_w8_r1_c1_s4, 81, 4, 8, 1, 1, 4)
TERN_MVN(tmv_t13_n6_w8_r1_c2_s4, 81, 6, 8, 1, 2, 4)
TERN_MVN(tmv_t13_n6_w8_r1_c1_s4, 81, 6, 8, 1, 1, 4)
TERN_MVN(tmv_t13_n8_w8_r1_c1_s4, 81, 8, 8, 1, 1, 4)
#ifdef TERN_LOTES_MORE
TERN_MVN(tmv_t13_n4_w16_r1_c2_s4, 81, 4, 16, 1, 2, 4)
TERN_MVN(tmv_t13_n6_w16_r1_c2_s4, 81, 6, 16, 1, 2, 4)
TERN_MVN(tmv_t13_n8_w16_r1_c1_s4, 81, 8, 16, 1, 1, 4)
TERN_MVN(tmv_t13_n4_w8_r2_c2_s4, 81, 4, 8, 2, 2, 4)
TERN_MVN(tmv_t13_n6_w8_r2_c1_s4, 81, 6, 8, 2, 1, 4)
TERN_MVN(tmv_t13_n8_w8_r2_c1_s4, 81, 8, 8, 2, 1, 4)
#endif
