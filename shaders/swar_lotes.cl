// A study: the 9B's SWAR products (spec.h SWAR_MVS / SWAR3_MVS) for 6 and 8 tokens a read of the weights, next to
// the kernels the engine uses today (up to 4 tokens), checked in the emulator (pc/gcn_emu.py) and
// timed on the console. Nothing here goes into kernels.bin (the 8-token kernels the engine uses are in
// shaders/swar8.h).
// Names as in spec.h: swar[3]_mv<tokens>_w<waves>[_s<split>], then _r<R> (the waves' sums gathered R tokens at a
// time) and _o5 (at least 5 waves a SIMD), as below.
#define SWAR8_NO_KERNELS
#include "chat_lab.cl"

// The waves' sums gathered R tokens at a time (SWAR_MVS_R / SWAR3_MVS_R): shaders/swar8.h, which chat_lab.cl
// includes; SWAR8_NO_KERNELS keeps its kernels out of this file, which makes them all itself.

// Plain: spec.h's macros with 6 and 8 tokens (the LDS grows with the tokens)
#define SWAR_SET_LOTES(N)                 \
    SWAR_MVS(swar_mv##N##_w4, N, 4, 1)    \
    SWAR_MVS(swar_mv##N##_w8, N, 8, 1)    \
    SWAR_MVS(swar_mv##N##_w8_s2, N, 8, 2) \
    SWAR_MVS(swar_mv##N##_w8_s4, N, 8, 4)
#define SWAR3_SET_LOTES(N)                  \
    SWAR3_MVS(swar3_mv##N##_w4, N, 4, 1)    \
    SWAR3_MVS(swar3_mv##N##_w8, N, 8, 1)    \
    SWAR3_MVS(swar3_mv##N##_w8_s2, N, 8, 2) \
    SWAR3_MVS(swar3_mv##N##_w8_s4, N, 8, 4)
SWAR_SET_LOTES(6)
SWAR_SET_LOTES(8)
SWAR3_SET_LOTES(6)
SWAR3_SET_LOTES(8)

// Gathered in rounds of R tokens (_r<R>): the LDS of today's 2- or 4-token kernels
#define SWAR_SET_R(N, R)                            \
    SWAR_MVS_R(swar_mv##N##_w4_r##R, N, 4, 1, R)    \
    SWAR_MVS_R(swar_mv##N##_w8_r##R, N, 8, 1, R)    \
    SWAR_MVS_R(swar_mv##N##_w16_r##R, N, 16, 1, R)  \
    SWAR_MVS_R(swar_mv##N##_w8_s2_r##R, N, 8, 2, R) \
    SWAR_MVS_R(swar_mv##N##_w8_s4_r##R, N, 8, 4, R)
#define SWAR3_SET_R(N, R)                             \
    SWAR3_MVS_R(swar3_mv##N##_w4_r##R, N, 4, 1, R)    \
    SWAR3_MVS_R(swar3_mv##N##_w8_r##R, N, 8, 1, R)    \
    SWAR3_MVS_R(swar3_mv##N##_w8_s2_r##R, N, 8, 2, R) \
    SWAR3_MVS_R(swar3_mv##N##_w8_s4_r##R, N, 8, 4, R)
SWAR_SET_R(6, 2)
SWAR_SET_R(8, 2)
SWAR_SET_R(8, 4)
SWAR3_SET_R(6, 2)
SWAR3_SET_R(8, 2)
SWAR3_SET_R(8, 4)

// The same asking the compiler for at least 5 waves a SIMD (_o5: fewer registers; the arithmetic of each token is the
// same). spec.h's macros start with the keyword `kernel`: a macro of that name adds the attribute to the instances
// below it (it does not expand itself again).
#define kernel kernel __attribute__((amdgpu_waves_per_eu(5)))
#define SWAR_SET_RO(N, R)                                \
    SWAR_MVS_R(swar_mv##N##_w4_r##R##_o5, N, 4, 1, R)    \
    SWAR_MVS_R(swar_mv##N##_w8_r##R##_o5, N, 8, 1, R)    \
    SWAR_MVS_R(swar_mv##N##_w8_s2_r##R##_o5, N, 8, 2, R) \
    SWAR_MVS_R(swar_mv##N##_w8_s4_r##R##_o5, N, 8, 4, R)
#define SWAR3_SET_RO(N, R)                                 \
    SWAR3_MVS_R(swar3_mv##N##_w4_r##R##_o5, N, 4, 1, R)    \
    SWAR3_MVS_R(swar3_mv##N##_w8_r##R##_o5, N, 8, 1, R)    \
    SWAR3_MVS_R(swar3_mv##N##_w8_s2_r##R##_o5, N, 8, 2, R) \
    SWAR3_MVS_R(swar3_mv##N##_w8_s4_r##R##_o5, N, 8, 4, R)
SWAR_SET_RO(6, 2)
SWAR_SET_RO(8, 2)
SWAR3_SET_RO(6, 2)
SWAR3_SET_RO(8, 2)
#undef kernel
