// The 27B's ternary kernels (tern.h) in every variant that pc/tern_pc_test.py checks on the PC and that were
// timed on the console. Names: tmv_<format>_n<tokens>_w<waves>_r<rows a lane>[_db: two table
// buffers][_ns: no bank skew, the codes packed with pack_tl4(..., skew=False)][_f: float activations][_s8 / _s4: 8- / 4-bit scales].
#include "tern.h"

#define TMV_SET(F, CBW, E, NT)                                           TERN_MV(tmv_##F##_n##NT##_w4_r1, CBW, E, NT, 4, 1, 0, 1)             TERN_MV(tmv_##F##_n##NT##_w8_r1, CBW, E, NT, 8, 1, 0, 1)             TERN_MV(tmv_##F##_n##NT##_w16_r1, CBW, E, NT, 16, 1, 0, 1)           TERN_MV(tmv_##F##_n##NT##_w8_r2, CBW, E, NT, 8, 2, 0, 1)             TERN_MV(tmv_##F##_n##NT##_w8_r1_db, CBW, E, NT, 8, 1, 1, 1)          TERN_MV(tmv_##F##_n##NT##_w4_r2, CBW, E, NT, 4, 2, 0, 1)             /* without the bank skew (plain tables, bank conflicts): what the skew buys */     TERN_MV(tmv_##F##_n##NT##_w8_r1_ns, CBW, E, NT, 8, 1, 0, 0)          TERN_MV(tmv_##F##_n##NT##_w8_r2_ns, CBW, E, NT, 8, 2, 0, 0)

TMV_SET(cb6, 6, 64, 1)
TMV_SET(cb6, 6, 64, 2)
TMV_SET(cb6, 6, 64, 3)
TMV_SET(t7, 7, 81, 1)
TMV_SET(t7, 7, 81, 2)
TMV_SET(t7, 7, 81, 3)
TMV_SET(t13, 13, 81, 1)
TMV_SET(t13, 13, 81, 2)
TMV_SET(t13, 13, 81, 3)

// 8-bit scales (one byte per row and block times a float per row)
#define TMV_S8(F, CBW, E, NT) TERN_MVS(tmv_##F##_n##NT##_w8_r1_s8, CBW, E, NT, 8, 1, 0, 1, 8)
TMV_S8(cb6, 6, 64, 1)
TMV_S8(cb6, 6, 64, 2)
TMV_S8(cb6, 6, 64, 3)
TMV_S8(t13, 13, 81, 1)
TMV_S8(t13, 13, 81, 2)
TMV_S8(t13, 13, 81, 3)

// 4-bit scales (a nibble per row and block times the row's largest scale times one of the tensor's 16 multipliers)
#define TMV_S4(F, CBW, E, NT) TERN_MVS(tmv_##F##_n##NT##_w8_r1_s4, CBW, E, NT, 8, 1, 0, 1, 4)
TMV_S4(t13, 13, 81, 1)
TMV_S4(t13, 13, 81, 2)
TMV_S4(t13, 13, 81, 3)

// float activations (had_f32 + TERN_MVF): to compare with the int8 path at long context
#define TMV_F(F, CBW, E, NT)                                         \
    TERN_MVF(tmv_##F##_n##NT##_w8_r1_f, CBW, E, NT, 8, 1, 16)        \
    TERN_MVF(tmv_##F##_n##NT##_w8_r1_f_s8, CBW, E, NT, 8, 1, 8)      \
    TERN_MVF(tmv_##F##_n##NT##_w8_r1_f_s4, CBW, E, NT, 8, 1, 4)
TMV_F(t13, 13, 81, 1)
TMV_F(t13, 13, 81, 2)
TMV_F(t13, 13, 81, 3)

TERN_SWAR(tsw_n1_w4, 1, 4)
TERN_SWAR(tsw_n1_w8, 1, 8)
TERN_SWAR(tsw_n2_w4, 2, 4)
TERN_SWAR(tsw_n2_w8, 2, 8)
TERN_SWAR(tsw_n3_w4, 3, 4)
TERN_SWAR(tsw_n3_w8, 3, 8)

// A plain read, timed next to them: group g reads per_group uint4 words from p + g * per_group (threads striding)
// and writes one word per thread, so the read cannot be dropped. The bandwidth this reaches is the floor to compare.
kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void tern_bw(global const t_uint4* restrict p, global uint* restrict out, uint n, uint per_group) {
    uint g = T_GID, t = T_LID;
    uint a = 0;
    global const t_uint4* q = p + (ulong)g * per_group;
    for (uint i = t; i < per_group; i += 256) {
        t_uint4 v = q[i];
        a ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    out[g * 256 + t] = a;
    (void)n;
}

// the coarse lm_head: 1-bit rows times the input in 8 or 4 bit planes
T1_MV(t1_mv_p8_w4, 8, 4)
T1_MV(t1_mv_p4_w4, 4, 4)
T1_MV(t1_mv_p8_w8, 8, 8)

// the activations before the codes (TERN_MVSX), and the codes one block ahead (TERN_MVP: _p, _pg with the tables by
// additions, _pdg with two table buffers): against w8_r1 for the same bits
#define TMV_X(F, CBW, E, NT) TERN_MVSX(tmv_##F##_n##NT##_w8_r1_x_s4, CBW, E, NT, 8, 1, 0, 1, 4)
TMV_X(t13, 13, 81, 1)
TMV_X(t13, 13, 81, 2)
TMV_X(t13, 13, 81, 3)
TERN_MVSX(tmv_cb6_n1_w8_r1_x, 6, 64, 1, 8, 1, 0, 1, 16)
#define TMV_P(NT)                                                        TERN_MVP(tmv_t13_n##NT##_w8_r1_p_s4, 81, NT, 8, 1, 0, 4, 0)          TERN_MVP(tmv_t13_n##NT##_w8_r1_pg_s4, 81, NT, 8, 1, 0, 4, 1)         TERN_MVP(tmv_t13_n##NT##_w16_r1_pdg_s4, 81, NT, 16, 1, 1, 4, 1)      TERN_MVP(tmv_t13_n##NT##_w4_r1_pg_s4, 81, NT, 4, 1, 0, 4, 1)         TERN_MVP(tmv_t13_n##NT##_w8_r1_p, 81, NT, 8, 1, 0, 16, 0)
TMV_P(1)
TMV_P(2)
TMV_P(3)
