// Ternary weights for the 27B (Ternary Bonsai 2.5 27B: weights {-1, 0, +1} x an fp16 scale per 128 columns, stored
// in a blockwise Hadamard basis, so the input of every matrix is rotated first: y = W' H (s * P x)).
//
// 1. had_q8: the rotation of the input (fast Walsh-Hadamard per block of 1024, the sign vector s, an optional
//    permutation P) fused with rmsnorm or silu * up, and the quantization to int8: x8 + one scale per 128 columns.
// 2. Matrix x vector by lookup tables in LDS ("tl4" layout, pc/tern.py): for every group of 4 columns a table
//    T[e] = sum_k pattern[e][k] * x8_k over the E patterns of 4 trits, and the weights are pattern indices:
//      cb6  6-bit codes into a 64-pattern codebook (1.5 bits a weight + the scale), E = 64;
//      t7   7-bit codes, the 81 patterns of 4 trits (exact ternary, 1.75 bits a weight + the scale), E = 81;
//      t13  the same 81-pattern codes by pairs in 13 bits (exact ternary, 1.625 bits a weight + the scale).
//    The patterns come at run time ([E][4] int, values in -2..2), so one kernel serves any codebook. Scales fp16, or
//    8 bits per (row, block) times a float per row.
// 3. The same products by "SWAR" (two rows' 2-bit trits in one word, two products per v_mad_i32_i24), to compare.
// 4. tern_sum: the partial sums of a split-K run.
//
// Written for GCN gfx701 (LLVM, OpenCL C 1.2 without its headers, as qwen35.cl) and for any OpenCL 1.2 device
// (pc/tern_pc_test.py runs it on the PC against numpy): the macros below hide the difference.
//
// ---- the tl4 layout and the table in LDS ------------------------------------------------------------------------
// Blocks of 128 columns (the scale's block) = 32 groups of 4. Rows in tiles of 64; lane l of a wave owns row
// tile * 64 + l, and l' = l & 31. Per row and block, 32 codes in a little-endian stream of 32 * CBW bits (6 or 7
// dwords): planes per (tile, block) = 64 x uint4 (dwords 0-3), 64 x uint2 (dwords 4-5), and for t7 64 x uint (6).
// The table of group g lives in LDS bank g: entry e at dword e * 32 + g, rows 0..E (row E repeats row 0). Lane l'
// reads, at step s of a block, the group (s + l') & 31: in each half wave the 32 lanes read 32 different banks,
// whatever their codes (no bank conflicts). Its address is code * 128 + 4 l' + 4 s with 4 s in the instruction's
// offset; when s + l' passes 31 this lands one row too far, so the stream stores, at position s, the code
// (e - [s + l' >= 32]) mod E instead of e (pc/tern.py pack_tl4), and row E covers e = 0.
// SKEW = 0 (the "_ns" variants, to measure what the skew buys): the stream holds group s at position s, unadjusted,
// and table g sits at dwords g * (E + 1) .. + E - 1 of its region (same size): every lane of a half wave reads table s
// at its own random entry, so the banks collide as in a plain lookup table (about 3.5 lanes a bank).
// Table words: 16-bit fields T + BIAS (BIAS = 4 * 2 * 127, patterns in -2..2, so every field is in 0..2032 and a
// block's 32 lookups sum to at most 65024: fields never carry). One token: two blocks' tables in one word (low, high
// half); two tokens: token 0 | token 1 of one block, added as one word; three tokens: that, plus token 2's in a second
// table.

#ifndef TERN_H
#define TERN_H

#ifdef __AMDGCN__
#ifndef COMMON_H                   // (common.h has them)
typedef unsigned int uint;
typedef unsigned short ushort;
typedef unsigned char uchar;
typedef unsigned long ulong;
#endif
#define T_LID __builtin_amdgcn_workitem_id_x()
#define T_GID __builtin_amdgcn_workgroup_id_x()
#define T_UNIFORM(x) __builtin_amdgcn_readfirstlane(x)
// LDS-only barrier: the waves' global loads stay in flight across it (a full fence would wait for them)
#define T_BARRIER() __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory")
#define T_FENCE_ALL()                                                \
    do {                                                             \
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");       \
        __builtin_amdgcn_s_barrier();                                \
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");       \
    } while (0)
typedef uint t_uint4 __attribute__((ext_vector_type(4)));
typedef uint t_uint2 __attribute__((ext_vector_type(2)));
typedef float t_float4 __attribute__((ext_vector_type(4)));
static inline float t_h2f(global const ushort* p) { return (float)*(global const _Float16*)p; }
static inline float t_rsq(float x) { return __builtin_amdgcn_rsqf(x); }
static inline float t_exp(float x) { return __builtin_exp2f(x * 1.44269504f); }
static inline float t_rint(float x) { return __builtin_rintf(x); }
static inline float t_fabs(float x) { return __builtin_fabsf(x); }
static inline float t_fmax(float a, float b) { return __builtin_fmaxf(a, b); }
// acc + a * b on signed 24-bit operands, a from a scalar register (one VALU op)
#define T_MAD24_S(acc, a, b) __asm__("v_mad_i32_i24 %0, %1, %2, %0" : "+v"(acc) : "s"(a), "v"(b))
#define T_FIX(x) __asm__("" : "+v"(x))   // no instruction: the compiler cannot see through it
#define T_MAD24_V(acc, a, b) __asm__("v_mad_i32_i24 %0, %1, %2, %0" : "+v"(acc) : "v"(a), "s"(b))
// (f & mask) | (r & ~mask) in one op (v_bfi_b32; the mask sits in a scalar register: VOP3 takes no literal)
static inline uint t_bfi(uint mask, uint f, uint r) {
    uint d;
    __asm__("v_bfi_b32 %0, %1, %2, %3" : "=v"(d) : "s"(mask), "v"(f), "v"(r));
    return d;
}
// a * b + c on 24-bit operands in one op (LLVM otherwise shifts and ORs); b sits in a scalar register
static inline uint t_mad24u(uint a, uint b, uint c) {
    uint d;
    __asm__("v_mad_u32_u24 %0, %1, %2, %3" : "=v"(d) : "v"(a), "s"(b), "v"(c));
    return d;
}
static inline int t_mad24i(int a, int b, int c) {
    int d;
    __asm__("v_mad_i32_i24 %0, %1, %2, %3" : "=v"(d) : "v"(a), "s"(b), "v"(c));
    return d;
}
#else
#define T_LID ((uint)get_local_id(0))
#define T_GID ((uint)get_group_id(0))
#define T_UNIFORM(x) (x)
#define T_BARRIER() barrier(CLK_LOCAL_MEM_FENCE)
#define T_FENCE_ALL() barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE)
typedef uint4 t_uint4;
typedef uint2 t_uint2;
typedef float4 t_float4;
static inline float t_h2f(global const ushort* p) { return vload_half(0, (global const half*)p); }
static inline float t_rsq(float x) { return rsqrt(x); }
static inline float t_exp(float x) { return exp(x); }
static inline float t_rint(float x) { return rint(x); }
static inline float t_fabs(float x) { return fabs(x); }
static inline float t_fmax(float a, float b) { return fmax(a, b); }
#define T_MAD24_S(acc, a, b) ((acc) = (int)((uint)(acc) + (uint)((int)(a) * (int)(b))))
#define T_FIX(x) ((void)(x))   // (no -ffast-math here)
#define T_MAD24_V(acc, a, b) T_MAD24_S(acc, a, b)
static inline uint t_bfi(uint mask, uint f, uint r) { return (f & mask) | (r & ~mask); }
static inline uint t_mad24u(uint a, uint b, uint c) { return a * b + c; }
static inline int t_mad24i(int a, int b, int c) { return (int)((uint)a * (uint)b + (uint)c); }
#endif

// Extra kernel attributes for the matrix kernels (pc/tern_evo.py tries e.g. ", amdgpu_waves_per_eu(4, 4)"): none here.
#ifndef T_KATTR
#define T_KATTR
#endif

// T_ACC: y += s * (sj * dx), in this order in every tl4 kernel. -ffast-math lets the compiler reassociate
// the products, and it does so differently in each kernel and token (srow taken out of a pair of blocks,
// dx * s before sj, ...): the same sums round differently. T_FIX on sj and on sj * dx pins the order, so two
// variants that sum the same blocks in the same order give the same bits (TERN_MVSX, TERN_MVP vs TERN_MVS).
#define T_ACC(ACC, S, SJ, DXV)                                                                              \
    {                                                                                                       \
        float t_ = (SJ) * (DXV);                                                                            \
        T_FIX(t_);                                                                                          \
        (ACC) += (float)(S) * t_;                                                                           \
    }

#define T_BIAS 1016                // 4 * 2 * 127 (patterns in -2..2): table fields are T + T_BIAS, in 0..2032
#define T_BIAS2 (T_BIAS * 65537)   // the same in both 16-bit fields
#define T_BLOCK_OFF (32 * T_BIAS)  // a block's 32 lookups carry 32 biases per field

// ---- 1. Hadamard rotation + int8 quantization -----------------------------------------------------------------
// One group of 256 threads per block of 1024 columns (K / 1024 groups). Element i of the block (column
// c = 1024 * blk + i) before the rotation: v_i = sign_i * F(perm ? perm[c] : c), with
//   mode 0: F(j) = x[j]
//   mode 1: F(j) = x[j] * w[j], and the rmsnorm factor r = rsqrt(mean(x^2) + eps) over the n = K columns of x goes
//           into dx (the int8 values do not depend on it)
//   mode 2: F(j) = silu(x[j]) * x[n + j] (x = gate | up, n = K)
// sign: K bits (bit set = -1). Then the Walsh-Hadamard butterflies (pairs i, i + h for h = 512, 256, ..., 1, in that
// order; pc/tern.py had_q8_ref does the same float operations), and per block of 128 outputs:
//   m = max |v|, x8 = rint(v * (127 / m)), dx = m / 127 / 32 (* r): x_rotated = dx * x8 (H normalised by 1 / 32);
//   xs = sum of the block's x8 (the SWAR kernels' start value).
// x8: 4 int8 a word, in column order. Token t of `count` tokens: x + t * xstride, x8 + t * K / 4, dx / xs + t * K / 128.
// The rotation shared by had_q8 and had_f32: r (the rmsnorm factor, mode 1) and this thread's outputs o0..o3.
#define T_HAD_CORE                                                                                                  \
    float r = 1.0f;                                                                                                 \
    if (mode == 1) {                                                                                                \
        float ss = 0.0f;                                                                                            \
        for (uint i = t; i < K; i += 256) ss += x[i] * x[i];                                                        \
        red[t] = ss;                                                                                                \
        T_FENCE_ALL();                                                                                              \
        for (uint s = 128; s > 0; s >>= 1) {                                                                        \
            if (t < s) red[t] += red[t + s];                                                                        \
            T_FENCE_ALL();                                                                                          \
        }                                                                                                           \
        r = t_rsq(red[0] / (float)K + eps);                                                                         \
    }                                                                                                               \
    float a[4];                                                                                                     \
    for (uint k = 0; k < 4; k++) {                                                                                  \
        uint i = t + 256 * k, c = blk * 1024 + i;                                                                   \
        uint j = perm ? perm[c] : c;                                                                                \
        float f = x[j];                                                                                             \
        if (mode == 1) f = f * w[j];                                                                                \
        else if (mode == 2) f = f / (1.0f + t_exp(-f)) * x[K + j];                                                  \
        a[k] = (sign[c >> 5] >> (c & 31)) & 1 ? -f : f;                                                             \
    }                                                                                                               \
    /* h = 512 and 256 inside the thread (elements t, t + 256, t + 512, t + 768) */                                 \
    float b0 = a[0] + a[2], b2 = a[0] - a[2], b1 = a[1] + a[3], b3 = a[1] - a[3];                                   \
    v[t] = b0 + b1;                                                                                                 \
    v[t + 256] = b0 - b1;                                                                                           \
    v[t + 512] = b2 + b3;                                                                                           \
    v[t + 768] = b2 - b3;                                                                                           \
    T_FENCE_ALL();                                                                                                  \
    for (uint h = 128; h > 0; h >>= 1) {     /* 512 butterflies a stage, two per thread */                          \
        for (uint q = 0; q < 2; q++) {                                                                              \
            uint bf = t + 256 * q, i = (bf / h) * 2 * h + (bf % h);                                                 \
            float p = v[i], u = v[i + h];                                                                           \
            v[i] = p + u;                                                                                           \
            v[i + h] = p - u;                                                                                       \
        }                                                                                                           \
        T_FENCE_ALL();                                                                                              \
    }                                                                                                               \
    /* thread t: outputs 4t .. 4t + 3 (unnormalised) */                                                             \
    float o0 = v[4 * t], o1 = v[4 * t + 1], o2 = v[4 * t + 2], o3 = v[4 * t + 3];                                   \
    (void)0

kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void had_q8(global const float* restrict x, global const float* restrict w, global const uint* restrict sign,
            global const uint* restrict perm, global uint* restrict x8, global float* restrict dx,
            global int* restrict xs, uint K, uint mode, float eps, uint xstride) {
    local float v[1024];
    local float red[256];
    uint t = T_LID, nblk = K >> 10, blk = T_GID % nblk, tok = T_GID / nblk;
    x += (ulong)tok * xstride;
    x8 += (ulong)tok * (K >> 2);
    dx += (ulong)tok * (K >> 7);
    xs += (ulong)tok * (K >> 7);
    T_HAD_CORE;
    // block of 128 = t / 32 (32 threads)
    red[t] = t_fmax(t_fmax(t_fabs(o0), t_fabs(o1)), t_fmax(t_fabs(o2), t_fabs(o3)));
    T_FENCE_ALL();
    for (uint s = 16; s > 0; s >>= 1) {
        if ((t & 31) < s) red[t] = t_fmax(red[t], red[t + s]);
        T_FENCE_ALL();
    }
    float m = red[t & ~31u];
    float inv = m > 0.0f ? 127.0f / m : 0.0f;
    int q0 = (int)t_rint(o0 * inv), q1 = (int)t_rint(o1 * inv), q2 = (int)t_rint(o2 * inv), q3 = (int)t_rint(o3 * inv);
    x8[blk * 256 + t] = (uint)(q0 & 255) | ((uint)(q1 & 255) << 8) | ((uint)(q2 & 255) << 16) | ((uint)(q3 & 255) << 24);
    T_FENCE_ALL();
    ((local int*)red)[t] = q0 + q1 + q2 + q3;
    T_FENCE_ALL();
    for (uint s = 16; s > 0; s >>= 1) {
        if ((t & 31) < s) ((local int*)red)[t] += ((local int*)red)[t + s];
        T_FENCE_ALL();
    }
    if ((t & 31) == 0) {
        dx[blk * 8 + (t >> 5)] = m / 127.0f * (1.0f / 32.0f) * r;
        xs[blk * 8 + (t >> 5)] = ((local int*)red)[t];
    }
}


// The same rotation without the quantization, for the float-activation matrix kernels (TERN_MVF): xr = H (s * P F(x))
// / 32 (* r in mode 1), K floats per token at xr + tok * K. Groups and arguments as had_q8.
kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void had_f32(global const float* restrict x, global const float* restrict w, global const uint* restrict sign,
             global const uint* restrict perm, global float* restrict xr, uint K, uint mode, float eps, uint xstride) {
    local float v[1024];
    local float red[256];
    uint t = T_LID, nblk = K >> 10, blk = T_GID % nblk, tok = T_GID / nblk;
    x += (ulong)tok * xstride;
    xr += (ulong)tok * K;
    T_HAD_CORE;
    float sc = (1.0f / 32.0f) * r;
    global float* o = xr + blk * 1024 + 4 * t;
    o[0] = o0 * sc;
    o[1] = o1 * sc;
    o[2] = o2 * sc;
    o[3] = o3 * sc;
}

// ---- 2. tl4 lookup-table matrix x vector ------------------------------------------------------------------------
// Y[tok][row] (+)= W x_tok for NT tokens (1, 2 or 3). A group = WAVES waves; wave w, row slot j < RPL: tile
// TILE0 + j * WAVES + w (TILE0 = row group * WAVES * RPL). All its waves share the tables of a chunk of columns
// (4 blocks for one token, 2 for two or three): each wave builds the table rows e = w, w + WAVES, ..., then (after
// one barrier) every wave looks up its rows. Two table buffers: the next chunk's tables are built while slower waves
// still read the current ones, so one barrier per chunk is enough (DB = 0: one buffer and two barriers).
// Split-K: the grid has (row groups) x split groups; group g takes row group g / split and the chunks
// [part * CH / split, (part + 1) * CH / split) of CH; with split > 1 it writes its sums to y + (part * NT + tok) * ypitch
// (tern_sum adds them), with split = 1 to y + tok * ypitch (acc = 1: adds to what is there).
// pat: [E][4] int, the values of each pattern in -2..2 (ternary patterns, or patterns in half units with the scale
// halved). Codes (CBW): 6 bits (cb6) or 7 bits (t7) each, 6 or 7 dwords per row and block; or 13 = t13: the 81-pattern
// codes by pairs, c = e0 + 81 e1 in 13 bits (81^2 < 2^13), 16 pairs = 208 bits a block, as many bits as the trits of
// the 5-trits-a-byte format; two blocks = 13 dwords per row: planes per (tile, pair of blocks) 3 x 64 uint4 + 64 uint.
// e1 = (c * 6473) >> 19 is exact for c < 6561, e0 = c - 81 e1: 24-bit multiplies, full rate.
// Scales (SC): 16 = fp16 per (row, block) at (tile * nb + b) * 64 + l; 8 = one byte there, times srow[row]
// (srow = the row's largest scale / 255, pc/tern.py pack_scales_u8); 4 = a nibble per (row, block), two blocks a
// byte (block 2u low, 2u + 1 high) at (tile * nb / 2 + u) * 64 + l, the scale = srow[row] * m[nibble] with srow the
// row's largest scale and m the tensor's 16 multipliers, stored after the rows: srow[ntiles * 64 + k]
// (pack_scales_u4). srow is ignored with SC 16.
// ntiles is always the whole tensor's tiles, also when only its first `rows` rows are wanted (a smaller grid: the
// tiles past it are never run, and a tile of the grid's last group past `rows` writes nothing): the multipliers are
// found with it.

#define T_CODE_DWORDS(CBW) ((CBW) == 6 ? 6 : 7)

// the code at stream position s (compile-time) of a row's block words d[], moved to bits P.. (junk above and below)
#define T_CODE_AT(d, CBW, s, P)                                                                                     \
    ((((CBW) * (s)) & 31) + (CBW) > 32                                                                              \
         ? (uint)(((((ulong)(d)[(((CBW) * (s)) >> 5) + 1]) << 32) | (d)[((CBW) * (s)) >> 5]) >>                    \
                  ((((CBW) * (s)) & 31) - (P)))                                                                     \
         : ((((CBW) * (s)) & 31) >= (P) ? (d)[((CBW) * (s)) >> 5] >> ((((CBW) * (s)) & 31) - (P))                 \
                                         : (d)[((CBW) * (s)) >> 5] << ((P) - (((CBW) * (s)) & 31))))

// bits [pos, pos + W) of a row's words d[] (pos compile-time), at the bottom
#define T_FIELD(d, pos, W)                                                                                          \
    ((((pos) & 31) + (W) > 32                                                                                  \
          ? (uint)(((((ulong)(d)[((pos) >> 5) + 1]) << 32) | (d)[(pos) >> 5]) >> ((pos) & 31))                  \
          : ((d)[(pos) >> 5] >> ((pos) & 31))) &                                                               \
     ((1u << (W)) - 1))

#define T_LDS_U16(addr) (*(local const ushort*)((local const uchar*)tab + (addr)))
#define T_LDS_U32(addr) (*(local const uint*)((local const uchar*)tab + (addr)))

// one lookup at stream position s of block i: address ad (code * 128 + 4 l', or code * 4 without the skew)
#define T_LOOK(ad, s, SKEW, E, NT, BOFS)                                                                            \
    {                                                                                                               \
        uint so_ = (SKEW) ? 4 * (s) : 4 * (s) * ((E) + 1);                                                          \
        if ((NT) == 1) {                                                                                            \
            s01 += T_LDS_U16((ad) + (BOFS) + so_ + (i >> 1) * REG * 4 + (i & 1) * 2);                               \
        } else {                                                                                                    \
            s01 += T_LDS_U32((ad) + (BOFS) + so_ + i * REG * 4);                                                    \
            if ((NT) == 3) s2 += T_LDS_U16((ad) + (BOFS) + so_ + 2 * REG * 4 + i * 2);                              \
        }                                                                                                           \
    }

// One chunk of columns: CC = chunk number, BOFS = the table buffer's byte offset (a constant: it ends up in the
// LDS instructions' offset field, not in a register).
#define TERN_CHUNK(CBW, E, NT, RPL, DB, SKEW, SC, X8F, CC, BOFS)                                                    \
    {                                                                                                               \
        uint b0 = (CC) * CBLK; /* first block of the chunk */                                                       \
        local uint* buf = tab + (BOFS) / 4;                                                                         \
        /* X8F: the activations first: vmcnt counts in order, so waiting for them before the build */               \
        /* leaves the codes in flight (asked for after them, they would be waited for too) */                       \
        uint xq_lo = 0, xq_hi = 0, xq_l2 = 0, xq_h2 = 0;                                                            \
        if (X8F) {                                                                                                  \
            xq_lo = (NT) == 1 ? x8[(b0 + 2 * hf) * 32 + lp] : x8[(b0 + hf) * 32 + lp];                              \
            xq_hi = (NT) == 1 ? x8[(b0 + 2 * hf + 1) * 32 + lp] : x8[xw + (b0 + hf) * 32 + lp];                     \
            if ((NT) == 3) {                                                                                        \
                xq_l2 = x8[2 * xw + b0 * 32 + lp];                                                                  \
                xq_h2 = x8[2 * xw + (b0 + 1) * 32 + lp];                                                            \
            }                                                                                                       \
        }                                                                                                           \
        /* the chunk's codes and scales */                                                                          \
        uint cd[RPL][CBLK][CW];                                                                                     \
        uint cu[RPL][(CBLK + 1) / 2][13];                                                                           \
        float scl[RPL][CBLK];                                                                                       \
        uint snib[RPL][(CBLK + 1) / 2];                                                                             \
        _Pragma("unroll") for (uint j = 0; j < (RPL); j++) {                                                        \
            /* X8F: no branch around the loads (a tile past the end reads the last one, and is not */               \
            /* stored), so the compiler can count the loads in flight instead of waiting for all */                 \
            if (!(X8F) && !live[j]) continue;                                                                       \
            const uint tl_ = (X8F) ? tcl[j] : tile[j];                                                              \
            if ((CBW) == 13) {                                                                                      \
                _Pragma("unroll") for (uint u = 0; u < CBLK / 2; u++) {                                             \
                    ulong tu = (ulong)tl_ * (nb >> 1) + (b0 >> 1) + u;                                              \
                    global const uint* cp = codes + tu * 64 * 13;                                                   \
                    t_uint4 a0 = ((global const t_uint4*)cp)[l], a1 = ((global const t_uint4*)(cp + 256))[l];       \
                    t_uint4 a2 = ((global const t_uint4*)(cp + 512))[l];                                            \
                    cu[j][u][0] = a0.x; cu[j][u][1] = a0.y; cu[j][u][2] = a0.z; cu[j][u][3] = a0.w;                 \
                    cu[j][u][4] = a1.x; cu[j][u][5] = a1.y; cu[j][u][6] = a1.z; cu[j][u][7] = a1.w;                 \
                    cu[j][u][8] = a2.x; cu[j][u][9] = a2.y; cu[j][u][10] = a2.z; cu[j][u][11] = a2.w;               \
                    cu[j][u][12] = cp[768 + l];                                                                     \
                }                                                                                                   \
            } else {                                                                                                \
                _Pragma("unroll") for (uint i = 0; i < CBLK; i++) {                                                 \
                    ulong tb = (ulong)tl_ * nb + b0 + i;                                                            \
                    global const uint* cp = codes + tb * 64 * CW;                                                   \
                    t_uint4 qa = ((global const t_uint4*)cp)[l];                                                    \
                    t_uint2 qb = ((global const t_uint2*)(cp + 256))[l];                                            \
                    cd[j][i][0] = qa.x; cd[j][i][1] = qa.y; cd[j][i][2] = qa.z; cd[j][i][3] = qa.w;                 \
                    cd[j][i][4] = qb.x; cd[j][i][5] = qb.y;                                                         \
                    if (CW == 7) cd[j][i][CW - 1] = cp[384 + l];                                                    \
                }                                                                                                   \
            }                                                                                                       \
            _Pragma("unroll") for (uint i = 0; i < CBLK; i++) {                                                     \
                ulong tb = (ulong)tl_ * nb + b0 + i;                                                                \
                if ((SC) == 4) {      /* the byte of blocks 2u, 2u + 1: its nibble is looked up later */            \
                    if ((i & 1) == 0)                                                                               \
                        snib[j][i >> 1] =                                                                           \
                            ((global const uchar*)sc)[((ulong)tl_ * (nb >> 1) + ((b0 + i) >> 1)) * 64 + l];         \
                } else if ((SC) == 8) {                                                                             \
                    scl[j][i] = (float)((global const uchar*)sc)[tb * 64 + l] * srw[j];                             \
                } else {                                                                                            \
                    scl[j][i] = t_h2f(sc + tb * 64 + l);                                                            \
                }                                                                                                   \
            }                                                                                                       \
        }                                                                                                           \
        /* build: lane (hf, lp) = bank lp of region `hf` (and of region 2 for NT 3) */                              \
        {                                                                                                           \
            int X[4], X2[4];                                                                                        \
            uint lo_w, hi_w;                                                                                        \
            if (X8F) {                                                                                              \
                lo_w = xq_lo;                                                                                       \
                hi_w = xq_hi;                                                                                       \
            } else if ((NT) == 1) {   /* blocks b0 + 2 hf (low half of the word) and b0 + 2 hf + 1 (high) */        \
                lo_w = x8[(b0 + 2 * hf) * 32 + lp];                                                                 \
                hi_w = x8[(b0 + 2 * hf + 1) * 32 + lp];                                                             \
            } else {                  /* block b0 + hf: token 0 (low), token 1 (high) */                            \
                lo_w = x8[(b0 + hf) * 32 + lp];                                                                     \
                hi_w = x8[xw + (b0 + hf) * 32 + lp];                                                                \
            }                                                                                                       \
            _Pragma("unroll") for (uint k = 0; k < 4; k++)                                                          \
                X[k] = (((int)(lo_w << (24 - 8 * k))) >> 24) + (((int)(hi_w << (24 - 8 * k))) >> 24) * 65536;      \
            if ((NT) == 3) {          /* region 2: token 2 of block b0 (low) and b0 + 1 (high) */                  \
                uint l2 = (X8F) ? xq_l2 : x8[2 * xw + b0 * 32 + lp];                                                \
                uint h2 = (X8F) ? xq_h2 : x8[2 * xw + (b0 + 1) * 32 + lp];                                          \
                _Pragma("unroll") for (uint k = 0; k < 4; k++)                                                      \
                    X2[k] = (((int)(l2 << (24 - 8 * k))) >> 24) + (((int)(h2 << (24 - 8 * k))) >> 24) * 65536;     \
            }                                                                                                       \
            /* X8F: every wave builds a row (w < nw <= 16 < E); without the zero-trip guard the compiler */         \
            /* cannot sink the x8 loads into it, behind the codes */                                                \
            for (uint e = w, f_ = (X8F); f_ || e < (E); e += nw, f_ = 0) {                                          \
                int p0 = pat[4 * e], p1 = pat[4 * e + 1], p2 = pat[4 * e + 2], p3 = pat[4 * e + 3];                 \
                int a = T_BIAS2;                                                                                    \
                T_MAD24_S(a, p0, X[0]);                                                                             \
                T_MAD24_S(a, p1, X[1]);                                                                             \
                T_MAD24_S(a, p2, X[2]);                                                                             \
                T_MAD24_S(a, p3, X[3]);                                                                             \
                local uint* rp = buf + hf * REG + lp * ((SKEW) ? 1 : (E) + 1);                                      \
                rp[e * ((SKEW) ? 32 : 1)] = (uint)a;                                                                \
                if ((SKEW) && e == 0) rp[(E) * 32] = (uint)a;                                                       \
                if ((NT) == 3) {                                                                                    \
                    int a2 = T_BIAS2;                                                                               \
                    T_MAD24_S(a2, p0, X2[0]);                                                                       \
                    T_MAD24_S(a2, p1, X2[1]);                                                                       \
                    T_MAD24_S(a2, p2, X2[2]);                                                                       \
                    T_MAD24_S(a2, p3, X2[3]);                                                                       \
                    if (hf == 0) {                                                                                  \
                        local uint* rq = buf + 2 * REG + lp * ((SKEW) ? 1 : (E) + 1);                               \
                        rq[e * ((SKEW) ? 32 : 1)] = (uint)a2;                                                       \
                        if ((SKEW) && e == 0) rq[(E) * 32] = (uint)a2;                                              \
                    }                                                                                               \
                }                                                                                                   \
            }                                                                                                       \
        }                                                                                                           \
        T_BARRIER();                                                                                                \
        /* lookups: per row slot and block, 32 steps; s01 / s2 sum the 16-bit fields */                            \
        _Pragma("unroll") for (uint j = 0; j < (RPL); j++) {                                                        \
            if (!(X8F) && !live[j]) continue;                                                                       \
            _Pragma("unroll") for (uint i = 0; i < CBLK; i++) {                                                     \
                uint s01 = (NT) == 1 ? (uint)(-T_BLOCK_OFF) : 0u, s2 = (uint)(-T_BLOCK_OFF);                        \
                if ((CBW) == 13) {                                                                                  \
                    _Pragma("unroll") for (uint p = 0; p < 16; p++) {                                               \
                        uint c = T_FIELD(cu[j][i >> 1], 208 * (i & 1) + 13 * p, 13);                                \
                        uint e1 = (c * 6473u) >> 19;   /* e0 = c - 81 e1; its address from c directly */            \
                        uint ad0, ad1;                                                                              \
                        if (SKEW) {                                                                                 \
                            ad1 = t_mad24u(e1, 128u, R0);                                                           \
                            ad0 = (uint)t_mad24i((int)e1, -10368, (int)t_mad24u(c, 128u, R0));                      \
                        } else {                                                                                    \
                            ad1 = e1 * 4u;                                                                          \
                            ad0 = (c - 81u * e1) * 4u;                                                              \
                        }                                                                                           \
                        T_LOOK(ad0, 2 * p, SKEW, E, NT, BOFS) \
                        T_LOOK(ad1, 2 * p + 1, SKEW, E, NT, BOFS)                                                   \
                    }                                                                                               \
                } else {                                                                                            \
                    _Pragma("unroll") for (uint s = 0; s < 32; s++) {                                               \
                        /* skewed: code * 128 + 4 l' (+ 4 s); plain: code * 4 (+ table s at 4 s (E + 1)) */         \
                        uint ad = (SKEW) ? t_bfi(MASK, T_CODE_AT(cd[j][i], CBW, s, 7), R0)                          \
                                         : T_CODE_AT(cd[j][i], CBW, s, 2) & (((1u << (CBW)) - 1) << 2);            \
                        T_LOOK(ad, s, SKEW, E, NT, BOFS)                                                            \
                    }                                                                                               \
                }                                                                                                   \
                uint blk = b0 + i;                                                                                  \
                float sj = (SC) == 4 ? srw[j] * mtab[(snib[j][i >> 1] >> (4 * (i & 1))) & 15] : scl[j][i];          \
                T_FIX(sj);                                                                                          \
                if ((NT) == 1) {                                                                                    \
                    T_ACC(yacc[j][0], (int)s01, sj, dx[blk])                                                        \
                } else {                                                                                            \
                    int i0 = (int)(s01 & 0xFFFFu) - T_BLOCK_OFF, i1 = (int)(s01 >> 16) - T_BLOCK_OFF;               \
                    T_ACC(yacc[j][0], i0, sj, dx[blk])                                                              \
                    T_ACC(yacc[j][1], i1, sj, dx[nb + blk])                                                         \
                    if ((NT) == 3) T_ACC(yacc[j][2], (int)s2, sj, dx[2 * nb + blk])                                 \
                }                                                                                                   \
            }                                                                                                       \
        }                                                                                                           \
        if (!(DB)) T_BARRIER();                                                                                     \
    }

// The full set of parameters; TERN_MV is the fp16-scale one.
#define TERN_MVS_IMPL(NAME, CBW, E, NT, WAVES, RPL, DB, SKEW, SC, X8F)                                              \
    kernel __attribute__((reqd_work_group_size(64 * (WAVES), 1, 1) T_KATTR))                                        \
    void NAME(global const uint* restrict codes, global const ushort* restrict sc, global const int* restrict pat,  \
              global const uint* restrict x8, global const float* restrict dx, global float* restrict y,            \
              uint K, uint rows, uint ntiles, uint split, uint ypitch, uint acc,                                    \
              global const float* restrict srow) {                                                                  \
        /* table regions: (E + 1) rows x 32 words; NT 1 and 2: two regions a buffer, NT 3: three */               \
        enum { REG = ((E) + 1) * 32, NREG = (NT) == 3 ? 3 : 2, BUF = NREG * REG, CW = T_CODE_DWORDS(CBW),          \
               CBLK = (NT) == 1 ? 4 : 2 };                                                                          \
        local uint tab[((DB) ? 2 : 1) * BUF];                                                                       \
        local float mtab[16]; /* SC 4: the tensor's scale multipliers */                                            \
        const uint MASK = ((1u << ((CBW) == 13 ? 7 : (CBW))) - 1) << 7;                                            \
        const uint nw = (WAVES);                                                                                    \
        uint l = T_LID & 63, lp = l & 31, hf = l >> 5;                                                              \
        uint w = T_UNIFORM(T_LID >> 6);                                                                             \
        uint nb = K >> 7, nch = nb / CBLK, xw = K >> 2;                                                             \
        uint rg = T_GID / split, part = T_GID % split;                                                              \
        uint c0 = part * nch / split, c1 = (part + 1) * nch / split;                                                \
        uint R0 = lp * 4;                                                                                           \
        uint tile[RPL], tcl[RPL];                                                                                   \
        bool live[RPL];                                                                                             \
        float yacc[RPL][3]; /* (3: the unused ones go away) */                                                      \
        float srw[RPL];                                                                                             \
        _Pragma("unroll") for (uint j = 0; j < (RPL); j++) {                                                        \
            tile[j] = T_UNIFORM(rg * (WAVES) * (RPL) + j * (WAVES) + w);                                            \
            live[j] = tile[j] < ntiles;                                                                             \
            tcl[j] = live[j] ? tile[j] : ntiles - 1;                                                                \
            srw[j] = ((SC) != 16 && tile[j] * 64 + l < rows) ? srow[tile[j] * 64 + l] : 0.0f;                       \
            _Pragma("unroll") for (uint t = 0; t < (NT); t++) yacc[j][t] = 0.0f;                                    \
        }                                                                                                           \
        /* (SC 4) visible after the first chunk's barrier, before any scale is used */                              \
        if ((SC) == 4 && T_LID < 16) mtab[T_LID] = srow[ntiles * 64 + T_LID];                                       \
        for (uint c = c0; c < c1; c += (DB) ? 2 : 1) {                                                              \
            TERN_CHUNK(CBW, E, NT, RPL, DB, SKEW, SC, X8F, c, 0)                                                    \
            if ((DB) && c + 1 < c1) TERN_CHUNK(CBW, E, NT, RPL, DB, SKEW, SC, X8F, c + 1, BUF * 4)                  \
        }                                                                                                           \
        _Pragma("unroll") for (uint j = 0; j < (RPL); j++) {                                                        \
            if (!live[j]) continue;                                                                                 \
            uint row = tile[j] * 64 + l;                                                                            \
            if (row >= rows) continue;                                                                              \
            _Pragma("unroll") for (uint t = 0; t < (NT); t++) {                                                     \
                global float* yp = y + ((ulong)(split > 1 ? part * (NT) + t : t)) * ypitch + row;                   \
                *yp = (split == 1 && acc) ? *yp + yacc[j][t] : yacc[j][t];                                          \
            }                                                                                                       \
        }                                                                                                           \
    }

// TERN_MVS: the activations asked for after the codes (what the engine has used so far); TERN_MVSX ("_x"):
// before them, so the codes are in flight during the table build and the barrier. Same arguments, grid, bits.
#define TERN_MVS(NAME, CBW, E, NT, WAVES, RPL, DB, SKEW, SC) TERN_MVS_IMPL(NAME, CBW, E, NT, WAVES, RPL, DB, SKEW, SC, 0)
#define TERN_MVSX(NAME, CBW, E, NT, WAVES, RPL, DB, SKEW, SC)                                                       \
    TERN_MVS_IMPL(NAME, CBW, E, NT, WAVES, RPL, DB, SKEW, SC, 1)
#define TERN_MV(NAME, CBW, E, NT, WAVES, RPL, DB, SKEW) TERN_MVS(NAME, CBW, E, NT, WAVES, RPL, DB, SKEW, 16)

// ---- 2b. the same with float activations (TERN_MVF) ------------------------------------------------------------
// For matrices whose inputs should not be quantized: xf = the rotated input in float (had_f32), token t at
// xf + t * K; dx is not read. The tables hold T = sum_k pattern_k * x_k in float (no bias); per chunk of 2 blocks,
// one region per (block, token) of (E + 1) rows x 32 floats, with the bank skew; lanes (hf, lp) build block
// b0 + hf's table of group lp for every token. One lookup per token and step (b32 read + float add): one token costs
// what the int8 path does, two and three a little more. Codes, scales, srow, the grid and the arguments are those of
// TERN_MVS (xf in x8's place), so the engine only swaps the buffer. One table buffer, two barriers a chunk.
#define T_LDS_F32(addr) (*(local const float*)((local const uchar*)tabf + (addr)))

#define TERN_MVF(NAME, CBW, E, NT, WAVES, RPL, SC)                                                                  \
    kernel __attribute__((reqd_work_group_size(64 * (WAVES), 1, 1) T_KATTR))                                        \
    void NAME(global const uint* restrict codes, global const ushort* restrict sc, global const int* restrict pat,  \
              global const float* restrict xf, global const float* restrict dx_unused, global float* restrict y,    \
              uint K, uint rows, uint ntiles, uint split, uint ypitch, uint acc,                                    \
              global const float* restrict srow) {                                                                  \
        enum { REG = ((E) + 1) * 32, BUF = 2 * (NT) * REG, CW = T_CODE_DWORDS(CBW), CBLK = 2 };                     \
        local float tabf[BUF];                                                                                      \
        local float mtab[16];                                                                                       \
        const uint MASK = ((1u << ((CBW) == 13 ? 7 : (CBW))) - 1) << 7;                                             \
        const uint nw = (WAVES);                                                                                    \
        uint l = T_LID & 63, lp = l & 31, hf = l >> 5;                                                              \
        uint w = T_UNIFORM(T_LID >> 6);                                                                             \
        uint nb = K >> 7, nch = nb / CBLK;                                                                          \
        uint rg = T_GID / split, part = T_GID % split;                                                              \
        uint c0 = part * nch / split, c1 = (part + 1) * nch / split;                                                \
        uint R0 = lp * 4;                                                                                           \
        uint tile[RPL];                                                                                             \
        bool live[RPL];                                                                                             \
        float yacc[RPL][3];                                                                                         \
        float srw[RPL];                                                                                             \
        (void)dx_unused;                                                                                            \
        _Pragma("unroll") for (uint j = 0; j < (RPL); j++) {                                                        \
            tile[j] = T_UNIFORM(rg * (WAVES) * (RPL) + j * (WAVES) + w);                                            \
            live[j] = tile[j] < ntiles;                                                                             \
            srw[j] = ((SC) != 16 && tile[j] * 64 + l < rows) ? srow[tile[j] * 64 + l] : 0.0f;                       \
            _Pragma("unroll") for (uint t = 0; t < (NT); t++) yacc[j][t] = 0.0f;                                    \
        }                                                                                                           \
        if ((SC) == 4 && T_LID < 16) mtab[T_LID] = srow[ntiles * 64 + T_LID];                                       \
        for (uint c = c0; c < c1; c++) {                                                                            \
            uint b0 = c * CBLK;                                                                                     \
            uint cd[RPL][CBLK][CW];                                                                                 \
            uint cu[RPL][1][13];                                                                                    \
            float scl[RPL][CBLK];                                                                                   \
            uint snib[RPL][1];                                                                                      \
            _Pragma("unroll") for (uint j = 0; j < (RPL); j++) {                                                    \
                if (!live[j]) continue;                                                                             \
                if ((CBW) == 13) {                                                                                  \
                    global const uint* cp = codes + ((ulong)tile[j] * (nb >> 1) + (b0 >> 1)) * 64 * 13;             \
                    t_uint4 a0 = ((global const t_uint4*)cp)[l], a1 = ((global const t_uint4*)(cp + 256))[l];       \
                    t_uint4 a2 = ((global const t_uint4*)(cp + 512))[l];                                            \
                    cu[j][0][0] = a0.x; cu[j][0][1] = a0.y; cu[j][0][2] = a0.z; cu[j][0][3] = a0.w;                 \
                    cu[j][0][4] = a1.x; cu[j][0][5] = a1.y; cu[j][0][6] = a1.z; cu[j][0][7] = a1.w;                 \
                    cu[j][0][8] = a2.x; cu[j][0][9] = a2.y; cu[j][0][10] = a2.z; cu[j][0][11] = a2.w;               \
                    cu[j][0][12] = cp[768 + l];                                                                     \
                } else {                                                                                            \
                    _Pragma("unroll") for (uint i = 0; i < CBLK; i++) {                                             \
                        global const uint* cp = codes + ((ulong)tile[j] * nb + b0 + i) * 64 * CW;                   \
                        t_uint4 qa = ((global const t_uint4*)cp)[l];                                                \
                        t_uint2 qb = ((global const t_uint2*)(cp + 256))[l];                                        \
                        cd[j][i][0] = qa.x; cd[j][i][1] = qa.y; cd[j][i][2] = qa.z; cd[j][i][3] = qa.w;             \
                        cd[j][i][4] = qb.x; cd[j][i][5] = qb.y;                                                     \
                        if (CW == 7) cd[j][i][CW - 1] = cp[384 + l];                                                \
                    }                                                                                               \
                }                                                                                                   \
                _Pragma("unroll") for (uint i = 0; i < CBLK; i++) {                                                 \
                    ulong tb = (ulong)tile[j] * nb + b0 + i;                                                        \
                    if ((SC) == 4) {                                                                                \
                        if (i == 0) snib[j][0] = ((global const uchar*)sc)[((ulong)tile[j] * (nb >> 1) + (b0 >> 1)) * 64 + l]; \
                    } else if ((SC) == 8) {                                                                         \
                        scl[j][i] = (float)((global const uchar*)sc)[tb * 64 + l] * srw[j];                         \
                    } else {                                                                                        \
                        scl[j][i] = t_h2f(sc + tb * 64 + l);                                                        \
                    }                                                                                               \
                }                                                                                                   \
            }                                                                                                       \
            /* build: lane (hf, lp) = block b0 + hf, group lp, every token */                                       \
            {                                                                                                       \
                float X[3][4];                                                                                      \
                _Pragma("unroll") for (uint t = 0; t < (NT); t++) {                                                 \
                    t_float4 xv = ((global const t_float4*)(xf + (ulong)t * K + (b0 + hf) * 128))[lp];              \
                    X[t][0] = xv.x; X[t][1] = xv.y; X[t][2] = xv.z; X[t][3] = xv.w;                                 \
                }                                                                                                   \
                for (uint e = w; e < (E); e += nw) {                                                                \
                    float p0 = (float)pat[4 * e], p1 = (float)pat[4 * e + 1], p2 = (float)pat[4 * e + 2];           \
                    float p3 = (float)pat[4 * e + 3];                                                               \
                    _Pragma("unroll") for (uint t = 0; t < (NT); t++) {                                             \
                        float v = p0 * X[t][0] + p1 * X[t][1] + p2 * X[t][2] + p3 * X[t][3];                        \
                        local float* rp = tabf + (hf * (NT) + t) * REG + lp;                                        \
                        rp[e * 32] = v;                                                                             \
                        if (e == 0) rp[(E) * 32] = v;                                                               \
                    }                                                                                               \
                }                                                                                                   \
            }                                                                                                       \
            T_BARRIER();                                                                                            \
            _Pragma("unroll") for (uint j = 0; j < (RPL); j++) {                                                    \
                if (!live[j]) continue;                                                                             \
                _Pragma("unroll") for (uint i = 0; i < CBLK; i++) {                                                 \
                    float af[3] = {0.0f, 0.0f, 0.0f};                                                               \
                    if ((CBW) == 13) {                                                                              \
                        _Pragma("unroll") for (uint p = 0; p < 16; p++) {                                           \
                            uint cc = T_FIELD(cu[j][0], 208 * i + 13 * p, 13);                                      \
                            uint e1 = (cc * 6473u) >> 19;                                                           \
                            uint ad1 = t_mad24u(e1, 128u, R0);                                                      \
                            uint ad0 = (uint)t_mad24i((int)e1, -10368, (int)t_mad24u(cc, 128u, R0));                \
                            _Pragma("unroll") for (uint t = 0; t < (NT); t++) {                                     \
                                af[t] += T_LDS_F32(ad0 + (i * (NT) + t) * REG * 4 + 4 * (2 * p));                   \
                                af[t] += T_LDS_F32(ad1 + (i * (NT) + t) * REG * 4 + 4 * (2 * p + 1));               \
                            }                                                                                       \
                        }                                                                                           \
                    } else {                                                                                        \
                        _Pragma("unroll") for (uint s = 0; s < 32; s++) {                                           \
                            uint ad = t_bfi(MASK, T_CODE_AT(cd[j][i], CBW, s, 7), R0);                              \
                            _Pragma("unroll") for (uint t = 0; t < (NT); t++)                                       \
                                af[t] += T_LDS_F32(ad + (i * (NT) + t) * REG * 4 + 4 * s);                          \
                        }                                                                                           \
                    }                                                                                               \
                    float sj = (SC) == 4 ? srw[j] * mtab[(snib[j][0] >> (4 * i)) & 15] : scl[j][i];                 \
                    _Pragma("unroll") for (uint t = 0; t < (NT); t++) yacc[j][t] += af[t] * sj;                     \
                }                                                                                                   \
            }                                                                                                       \
            T_BARRIER();                                                                                            \
        }                                                                                                           \
        _Pragma("unroll") for (uint j = 0; j < (RPL); j++) {                                                        \
            if (!live[j]) continue;                                                                                 \
            uint row = tile[j] * 64 + l;                                                                            \
            if (row >= rows) continue;                                                                              \
            _Pragma("unroll") for (uint t = 0; t < (NT); t++) {                                                     \
                global float* yp = y + ((ulong)(split > 1 ? part * (NT) + t : t)) * ypitch + row;                   \
                *yp = (split == 1 && acc) ? *yp + yacc[j][t] : yacc[j][t];                                          \
            }                                                                                                       \
        }                                                                                                           \
    }

// ---- 2c. t13 with the codes asked for one block ahead (TERN_MVP) ----------------------------------------------
// As TERN_MVS for t13 with the bank skew (CBW 13, SKEW 1): the same arguments, grid, split, sums and bits. A pair
// of blocks' 13 code dwords stay in registers; when its block 0 is done the next pair's dwords 0..7 are asked for,
// when its block 1 is done dwords 8..12: every load has a block's lookups to arrive, and loads are in flight across
// both barriers. The next chunk's activations are asked for before those codes (vmcnt counts in order), right after
// the current tables are built. GEN 1: the tables of the canonical 81 patterns (e = sum (t_k + 1) 3^k) by additions,
// about one VALU op an entry instead of 4 (8 with three tokens); pat is not read, so GEN needs those patterns (t13,
// t7), not a codebook. DB as TERN_MVS.
#ifdef __AMDGCN__
static inline float t_hreg(uint h) {               // fp16 bits in a register -> float
    union { ushort u; _Float16 f; } c = {(ushort)h};
    return (float)c.f;
}
#else
static inline float t_hreg(uint h) {               // fp16 bits -> float (finite values)
    uint e = (h >> 10) & 31u, m = h & 1023u;
    float v = e ? ldexp((float)(m | 1024u), (int)e - 25) : ldexp((float)m, -24);
    return (h & 0x8000u) ? -v : v;
}
#endif

#define TP_XLOAD(NT, B0)                                                                                            \
    {                                                                                                               \
        uint b_ = (B0);                                                                                             \
        if ((NT) == 1) {                                                                                            \
            xa = x8[(b_ + 2 * hf) * 32 + lp];                                                                       \
            xb = x8[(b_ + 2 * hf + 1) * 32 + lp];                                                                   \
        } else {                                                                                                    \
            xa = x8[(b_ + hf) * 32 + lp];                                                                           \
            xb = x8[xw + (b_ + hf) * 32 + lp];                                                                      \
        }                                                                                                           \
        if ((NT) == 3) {                                                                                            \
            xc = x8[2 * xw + b_ * 32 + lp];                                                                         \
            xd = x8[2 * xw + (b_ + 1) * 32 + lp];                                                                   \
        }                                                                                                           \
    }

#define TP_LOAD_A(RPL, SC, PR)                                                                                      \
    _Pragma("unroll") for (uint j = 0; j < (RPL); j++) {                                                            \
        ulong tu = (ulong)tcl[j] * (nb >> 1) + (PR);   /* no branch: see TERN_MVSX */                               \
        global const uint* cp = codes + tu * 64 * 13;                                                               \
        t_uint4 a0 = ((global const t_uint4*)cp)[l], a1 = ((global const t_uint4*)(cp + 256))[l];                   \
        cu[j][0] = a0.x; cu[j][1] = a0.y; cu[j][2] = a0.z; cu[j][3] = a0.w;                                         \
        cu[j][4] = a1.x; cu[j][5] = a1.y; cu[j][6] = a1.z; cu[j][7] = a1.w;                                         \
        sr[j][0] = (SC) == 4 ? (uint)((global const uchar*)sc)[tu * 64 + l]                                         \
                 : (SC) == 8 ? (uint)((global const uchar*)sc)[2 * tu * 64 + l] : (uint)sc[2 * tu * 64 + l];        \
    }

#define TP_LOAD_B(RPL, SC, PR)                                                                                      \
    _Pragma("unroll") for (uint j = 0; j < (RPL); j++) {                                                            \
        ulong tu = (ulong)tcl[j] * (nb >> 1) + (PR);   /* no branch: see TERN_MVSX */                               \
        global const uint* cp = codes + tu * 64 * 13;                                                               \
        t_uint4 a2 = ((global const t_uint4*)(cp + 512))[l];                                                        \
        cu[j][8] = a2.x; cu[j][9] = a2.y; cu[j][10] = a2.z; cu[j][11] = a2.w;                                       \
        cu[j][12] = cp[768 + l];                                                                                    \
        if ((SC) == 8) sr[j][1] = ((global const uchar*)sc)[(2 * tu + 1) * 64 + l];                                 \
        else if ((SC) != 4) sr[j][1] = sc[(2 * tu + 1) * 64 + l];                                                   \
    }

#define TP_SJ(SC, H)                                                                                                \
    ((SC) == 4 ? srw[j] * mtab[(sr[j][H] >> (4 * (H))) & 15]                                                        \
               : (SC) == 8 ? (float)sr[j][H] * srw[j] : t_hreg(sr[j][H]))

#define TP_ROW3(R, EQ, B, X0, E)                                                                                    \
    {                                                                                                               \
        (R)[(EQ) * 32] = (uint)((B) - (X0));                                                                        \
        (R)[((EQ) + 1) * 32] = (uint)(B);                                                                           \
        (R)[((EQ) + 2) * 32] = (uint)((B) + (X0));                                                                  \
        if ((EQ) == 0) (R)[(E) * 32] = (uint)((B) - (X0));                                                          \
    }

#define TP_BUILD(E, NT, GEN)                                                                                        \
    {                                                                                                               \
        int X[4], X2[4];                                                                                            \
        _Pragma("unroll") for (uint k = 0; k < 4; k++) {                                                            \
            X[k] = (((int)(xa << (24 - 8 * k))) >> 24) + (((int)(xb << (24 - 8 * k))) >> 24) * 65536;               \
            X2[k] = (((int)(xc << (24 - 8 * k))) >> 24) + (((int)(xd << (24 - 8 * k))) >> 24) * 65536;              \
        }                                                                                                           \
        local uint* rp = buf + hf * REG + lp;                                                                       \
        local uint* rq = buf + 2 * REG + lp;                                                                        \
        if (GEN) {   /* wave w: the rows e = 9 q + 3 d1 + d0 of each q = d2 + 3 d3 = w (mod waves) */               \
            _Pragma("unroll") for (uint q = 0; q < 9; q++) {                                                        \
                if (q % nw != w) continue;                                                                          \
                int a = T_BIAS2 + ((int)(q % 3) - 1) * X[2] + ((int)(q / 3) - 1) * X[3];                            \
                int a2 = T_BIAS2 + ((int)(q % 3) - 1) * X2[2] + ((int)(q / 3) - 1) * X2[3];                         \
                _Pragma("unroll") for (uint d = 0; d < 3; d++) {                                                    \
                    int b = a + ((int)d - 1) * X[1], b2 = a2 + ((int)d - 1) * X2[1];                                \
                    TP_ROW3(rp, 9 * q + 3 * d, b, X[0], E)                                                          \
                    if ((NT) == 3 && hf == 0) TP_ROW3(rq, 9 * q + 3 * d, b2, X2[0], E)                              \
                }                                                                                                   \
            }                                                                                                       \
        } else {                                                                                                    \
            /* every wave builds a row (w < nw <= 16 < E): no zero-trip guard to sink the x8 loads into */          \
            for (uint e = w, f_ = 1; f_ || e < (E); e += nw, f_ = 0) {                                              \
                int p0 = pat[4 * e], p1 = pat[4 * e + 1], p2 = pat[4 * e + 2], p3 = pat[4 * e + 3];                 \
                int a = T_BIAS2;                                                                                    \
                T_MAD24_S(a, p0, X[0]);                                                                             \
                T_MAD24_S(a, p1, X[1]);                                                                             \
                T_MAD24_S(a, p2, X[2]);                                                                             \
                T_MAD24_S(a, p3, X[3]);                                                                             \
                rp[e * 32] = (uint)a;                                                                               \
                if (e == 0) rp[(E) * 32] = (uint)a;                                                                 \
                if ((NT) == 3) {                                                                                    \
                    int a2 = T_BIAS2;                                                                               \
                    T_MAD24_S(a2, p0, X2[0]);                                                                       \
                    T_MAD24_S(a2, p1, X2[1]);                                                                       \
                    T_MAD24_S(a2, p2, X2[2]);                                                                       \
                    T_MAD24_S(a2, p3, X2[3]);                                                                       \
                    if (hf == 0) {                                                                                  \
                        rq[e * 32] = (uint)a2;                                                                      \
                        if (e == 0) rq[(E) * 32] = (uint)a2;                                                        \
                    }                                                                                               \
                }                                                                                                   \
            }                                                                                                       \
        }                                                                                                           \
    }

#define TP_BLOCK(E, NT, SC, BOFS, D, FB, I, H)                                                                      \
    {                                                                                                               \
        const uint i = (I);                                                                                         \
        uint s01 = (NT) == 1 ? (uint)(-T_BLOCK_OFF) : 0u, s2 = (uint)(-T_BLOCK_OFF);                                \
        _Pragma("unroll") for (uint p = 0; p < 16; p++) {                                                           \
            uint cq = T_FIELD(D, (FB) + 13 * p, 13);                                                                \
            uint e1 = (cq * 6473u) >> 19;                                                                           \
            uint ad1 = t_mad24u(e1, 128u, R0);                                                                      \
            uint ad0 = (uint)t_mad24i((int)e1, -10368, (int)t_mad24u(cq, 128u, R0));                                \
            T_LOOK(ad0, 2 * p, 1, E, NT, BOFS)                                                                      \
            T_LOOK(ad1, 2 * p + 1, 1, E, NT, BOFS)                                                                  \
        }                                                                                                           \
        uint blk = b0 + i;                                                                                          \
        float sj = TP_SJ(SC, H);                                                                                    \
        T_FIX(sj);                                                                                                  \
        if ((NT) == 1) {                                                                                            \
            T_ACC(yacc[j][0], (int)s01, sj, dx[blk])                                                                \
        } else {                                                                                                    \
            int i0 = (int)(s01 & 0xFFFFu) - T_BLOCK_OFF, i1 = (int)(s01 >> 16) - T_BLOCK_OFF;                       \
            T_ACC(yacc[j][0], i0, sj, dx[blk])                                                                      \
            T_ACC(yacc[j][1], i1, sj, dx[nb + blk])                                                                 \
            if ((NT) == 3) T_ACC(yacc[j][2], (int)s2, sj, dx[2 * nb + blk])                                         \
        }                                                                                                           \
    }

#define TP_CHUNK(E, NT, RPL, DB, SC, GEN, CC, BOFS)                                                                 \
    {                                                                                                               \
        uint b0 = (CC) * CBLK;                                                                                      \
        local uint* buf = tab + (BOFS) / 4;                                                                         \
        TP_BUILD(E, NT, GEN)                                                                                        \
        TP_XLOAD(NT, (CC) + 1 < c1 ? b0 + CBLK : b0)   /* before the codes asked for below; no branch */            \
        T_BARRIER();                                                                                                \
        _Pragma("unroll") for (uint u = 0; u < PP; u++) {                                                           \
            uint pn = (CC) * PP + u + 1;             /* the next pair */                                            \
            uint ch[RPL][2];                                                                                        \
            _Pragma("unroll") for (uint j = 0; j < (RPL); j++) {                                                    \
                TP_BLOCK(E, NT, SC, BOFS, cu[j], 0, 2 * u, 0)                                                       \
                ch[j][0] = cu[j][6]; ch[j][1] = cu[j][7];   /* block 1 starts in them */                            \
                if ((SC) == 4) sr[j][1] = sr[j][0];                                                                 \
            }                                                                                                       \
            TP_LOAD_A(RPL, SC, pn < pend ? pn : pend - 1)   /* past the end: a harmless reload */                   \
            _Pragma("unroll") for (uint j = 0; j < (RPL); j++) {                                                    \
                uint d1[7] = {ch[j][0], ch[j][1], cu[j][8], cu[j][9], cu[j][10], cu[j][11], cu[j][12]};             \
                TP_BLOCK(E, NT, SC, BOFS, d1, 16, 2 * u + 1, 1)                                                     \
            }                                                                                                       \
            TP_LOAD_B(RPL, SC, pn < pend ? pn : pend - 1)                                                           \
        }                                                                                                           \
        if (!(DB)) T_BARRIER();                                                                                     \
    }

#define TERN_MVP(NAME, E, NT, WAVES, RPL, DB, SC, GEN)                                                              \
    kernel __attribute__((reqd_work_group_size(64 * (WAVES), 1, 1) T_KATTR))                                        \
    void NAME(global const uint* restrict codes, global const ushort* restrict sc, global const int* restrict pat,  \
              global const uint* restrict x8, global const float* restrict dx, global float* restrict y,            \
              uint K, uint rows, uint ntiles, uint split, uint ypitch, uint acc,                                    \
              global const float* restrict srow) {                                                                  \
        enum { REG = ((E) + 1) * 32, NREG = (NT) == 3 ? 3 : 2, BUF = NREG * REG, CBLK = (NT) == 1 ? 4 : 2,          \
               PP = CBLK / 2 };                                                                                     \
        local uint tab[((DB) ? 2 : 1) * BUF];                                                                       \
        local float mtab[16];                                                                                       \
        const uint nw = (WAVES);                                                                                    \
        uint l = T_LID & 63, lp = l & 31, hf = l >> 5;                                                              \
        uint w = T_UNIFORM(T_LID >> 6);                                                                             \
        uint nb = K >> 7, nch = nb / CBLK, xw = K >> 2;                                                             \
        uint rg = T_GID / split, part = T_GID % split;                                                              \
        uint c0 = part * nch / split, c1 = (part + 1) * nch / split, pend = c1 * PP;                                \
        uint R0 = lp * 4;                                                                                           \
        uint tile[RPL], tcl[RPL];                                                                                   \
        bool live[RPL];                                                                                             \
        float yacc[RPL][3];                                                                                         \
        float srw[RPL];                                                                                             \
        uint cu[RPL][13], sr[RPL][2];                                                                               \
        uint xa = 0, xb = 0, xc = 0, xd = 0;                                                                        \
        (void)pat;                                                                                                  \
        _Pragma("unroll") for (uint j = 0; j < (RPL); j++) {                                                        \
            tile[j] = T_UNIFORM(rg * (WAVES) * (RPL) + j * (WAVES) + w);                                            \
            live[j] = tile[j] < ntiles;                                                                             \
            tcl[j] = live[j] ? tile[j] : ntiles - 1;                                                                \
            srw[j] = ((SC) != 16 && tile[j] * 64 + l < rows) ? srow[tile[j] * 64 + l] : 0.0f;                       \
            sr[j][0] = sr[j][1] = 0;                                                                                \
            _Pragma("unroll") for (uint t = 0; t < (NT); t++) yacc[j][t] = 0.0f;                                    \
        }                                                                                                           \
        if ((SC) == 4 && T_LID < 16) mtab[T_LID] = srow[ntiles * 64 + T_LID];                                       \
        if (c0 < c1) {                                                                                              \
            TP_XLOAD(NT, c0 * CBLK)                                                                                 \
            TP_LOAD_A(RPL, SC, c0 * PP)                                                                             \
            TP_LOAD_B(RPL, SC, c0 * PP)                                                                             \
        }                                                                                                           \
        for (uint c = c0; c < c1; c += (DB) ? 2 : 1) {                                                              \
            TP_CHUNK(E, NT, RPL, DB, SC, GEN, c, 0)                                                                 \
            if ((DB) && c + 1 < c1) TP_CHUNK(E, NT, RPL, DB, SC, GEN, c + 1, BUF * 4)                               \
        }                                                                                                           \
        _Pragma("unroll") for (uint j = 0; j < (RPL); j++) {                                                        \
            if (!live[j]) continue;                                                                                 \
            uint row = tile[j] * 64 + l;                                                                            \
            if (row >= rows) continue;                                                                              \
            _Pragma("unroll") for (uint t = 0; t < (NT); t++) {                                                     \
                global float* yp = y + ((ulong)(split > 1 ? part * (NT) + t : t)) * ypitch + row;                   \
                *yp = (split == 1 && acc) ? *yp + yacc[j][t] : yacc[j][t];                                          \
            }                                                                                                       \
        }                                                                                                           \
    }

// ---- 2d. four, six or eight tokens a dispatch (TERN_MVN; the prompt's batches, chat/engine_t27.inc t27_tl4r) ----
// t13 with the bank skew and the activations asked for first, as TERN_MVSX: the same arguments, grid and split.
// NT / 2 pairs of tokens: a table word = token 2p (low field) | token 2p + 1 (high) of one block, one region of
// (E + 1) x 32 words per (block, pair), and each code is looked up once per pair (a b32 read and an add): the code's
// extraction and its address are paid once for all the tokens. CB = blocks a chunk: 2 (lane (hf, lp) builds block
// b0 + hf's tables of group lp, every pair) or 1 (it builds the block's pairs 2q + hf): CB x NT / 2 regions of LDS.
// One table buffer, two barriers a chunk. The parts of a split run are whole pairs of blocks, as with two and three
// tokens. Scales: SC 4 or 16.
#define TN_BUILD(E, BB)                                                                                             \
    {                                                                                                               \
        int X[NQ][4];                                                                                               \
        local uint* rp[NQ];                                                                                         \
        _Pragma("unroll") for (uint q = 0; q < NQ; q++) {                                                           \
            /* (CB 1 with an odd number of pairs: the second half builds the last pair again, the same words) */    \
            uint pr = CBLK == 2 ? q : 2 * q + hf, pc = pr < NP ? pr : NP - 1;                                       \
            uint bk = CBLK == 2 ? (BB) + hf : (BB);                                                                 \
            uint lo_w = x8[(2 * pc) * xw + bk * 32 + lp], hi_w = x8[(2 * pc + 1) * xw + bk * 32 + lp];              \
            _Pragma("unroll") for (uint k = 0; k < 4; k++)                                                          \
                X[q][k] = (((int)(lo_w << (24 - 8 * k))) >> 24) + (((int)(hi_w << (24 - 8 * k))) >> 24) * 65536;    \
            rp[q] = tab + (CBLK == 2 ? hf * NP + q : pc) * REG + lp;                                                \
        }                                                                                                           \
        for (uint e = w; e < (E); e += nw) {                                                                        \
            int p0 = pat[4 * e], p1 = pat[4 * e + 1], p2 = pat[4 * e + 2], p3 = pat[4 * e + 3];                     \
            _Pragma("unroll") for (uint q = 0; q < NQ; q++) {                                                       \
                int a = T_BIAS2;                                                                                    \
                T_MAD24_S(a, p0, X[q][0]);                                                                          \
                T_MAD24_S(a, p1, X[q][1]);                                                                          \
                T_MAD24_S(a, p2, X[q][2]);                                                                          \
                T_MAD24_S(a, p3, X[q][3]);                                                                          \
                rp[q][e * 32] = (uint)a;                                                                            \
                if (e == 0) rp[q][(E) * 32] = (uint)a;                                                              \
            }                                                                                                       \
        }                                                                                                           \
    }

// one block's lookups and sums: D = the pair's 13 code words, FB = the block's first bit in them, BLK = the block,
// RI = its place among the chunk's regions, H = which of the pair it is
#define TN_BLOCK(E, SC, D, FB, BLK, RI, H)                                                                          \
    {                                                                                                               \
        uint sp[NP];                                                                                                \
        _Pragma("unroll") for (uint p = 0; p < NP; p++) sp[p] = 0u;                                                 \
        _Pragma("unroll") for (uint q = 0; q < 16; q++) {                                                           \
            uint cq = T_FIELD(D, (FB) + 13 * q, 13);                                                                \
            uint e1 = (cq * 6473u) >> 19;                                                                           \
            uint ad1 = t_mad24u(e1, 128u, R0);                                                                      \
            uint ad0 = (uint)t_mad24i((int)e1, -10368, (int)t_mad24u(cq, 128u, R0));                                \
            _Pragma("unroll") for (uint p = 0; p < NP; p++) {                                                       \
                sp[p] += T_LDS_U32(ad0 + 4 * (2 * q) + ((RI) * NP + p) * REG * 4);                                  \
                sp[p] += T_LDS_U32(ad1 + 4 * (2 * q + 1) + ((RI) * NP + p) * REG * 4);                              \
                T_FIX(sp[p]);   /* (pinned: else every read of the block may come before the first add) */          \
            }                                                                                                       \
        }                                                                                                           \
        float sj = (SC) == 4 ? srw[j] * mtab[(snib[j] >> (4 * (H))) & 15] : scl[j][H];                              \
        T_FIX(sj);                                                                                                  \
        _Pragma("unroll") for (uint p = 0; p < NP; p++) {                                                           \
            int i0 = (int)(sp[p] & 0xFFFFu) - T_BLOCK_OFF, i1 = (int)(sp[p] >> 16) - T_BLOCK_OFF;                   \
            T_ACC(yacc[j][2 * p], i0, sj, dx[(2 * p) * nb + (BLK)])                                                 \
            T_ACC(yacc[j][2 * p + 1], i1, sj, dx[(2 * p + 1) * nb + (BLK)])                                         \
        }                                                                                                           \
    }

#define TERN_MVN(NAME, E, NT, WAVES, RPL, CB, SC)                                                                   \
    kernel __attribute__((reqd_work_group_size(64 * (WAVES), 1, 1) T_KATTR))                                        \
    void NAME(global const uint* restrict codes, global const ushort* restrict sc, global const int* restrict pat,  \
              global const uint* restrict x8, global const float* restrict dx, global float* restrict y,            \
              uint K, uint rows, uint ntiles, uint split, uint ypitch, uint acc,                                    \
              global const float* restrict srow) {                                                                  \
        enum { REG = ((E) + 1) * 32, NP = (NT) / 2, CBLK = (CB), NQ = CBLK == 2 ? NP : (NP + 1) / 2,                \
               BUF = NP * CBLK * REG };                                                                             \
        local uint tab[BUF];                                                                                        \
        local float mtab[16];                                                                                       \
        const uint nw = (WAVES);                                                                                    \
        uint l = T_LID & 63, lp = l & 31, hf = l >> 5;                                                              \
        uint w = T_UNIFORM(T_LID >> 6);                                                                             \
        uint nb = K >> 7, nch = nb / 2, xw = K >> 2;                                                                \
        uint rg = T_GID / split, part = T_GID % split;                                                              \
        uint c0 = part * nch / split, c1 = (part + 1) * nch / split;                                                \
        uint R0 = lp * 4;                                                                                           \
        uint tile[RPL], tcl[RPL];                                                                                   \
        bool live[RPL];                                                                                             \
        float yacc[RPL][NT];                                                                                        \
        float srw[RPL];                                                                                             \
        _Pragma("unroll") for (uint j = 0; j < (RPL); j++) {                                                        \
            tile[j] = T_UNIFORM(rg * (WAVES) * (RPL) + j * (WAVES) + w);                                            \
            live[j] = tile[j] < ntiles;                                                                             \
            tcl[j] = live[j] ? tile[j] : ntiles - 1;                                                                \
            srw[j] = ((SC) != 16 && tile[j] * 64 + l < rows) ? srow[tile[j] * 64 + l] : 0.0f;                       \
            _Pragma("unroll") for (uint t = 0; t < (NT); t++) yacc[j][t] = 0.0f;                                    \
        }                                                                                                           \
        if ((SC) == 4 && T_LID < 16) mtab[T_LID] = srow[ntiles * 64 + T_LID];                                       \
        for (uint c = c0; c < c1; c++) {                                                                            \
            uint b0 = 2 * c;                                                                                        \
            uint cu[RPL][13], snib[RPL];                                                                            \
            float scl[RPL][2];                                                                                      \
            _Pragma("unroll") for (uint j = 0; j < (RPL); j++) {                                                    \
                ulong tu = (ulong)tcl[j] * (nb >> 1) + c;                                                           \
                global const uint* cp = codes + tu * 64 * 13;                                                       \
                t_uint4 a0 = ((global const t_uint4*)cp)[l], a1 = ((global const t_uint4*)(cp + 256))[l];           \
                t_uint4 a2 = ((global const t_uint4*)(cp + 512))[l];                                                \
                cu[j][0] = a0.x; cu[j][1] = a0.y; cu[j][2] = a0.z; cu[j][3] = a0.w;                                 \
                cu[j][4] = a1.x; cu[j][5] = a1.y; cu[j][6] = a1.z; cu[j][7] = a1.w;                                 \
                cu[j][8] = a2.x; cu[j][9] = a2.y; cu[j][10] = a2.z; cu[j][11] = a2.w;                               \
                cu[j][12] = cp[768 + l];                                                                            \
                if ((SC) == 4) {                                                                                    \
                    snib[j] = ((global const uchar*)sc)[tu * 64 + l];                                               \
                } else {                                                                                            \
                    scl[j][0] = t_h2f(sc + (2 * tu) * 64 + l);                                                      \
                    scl[j][1] = t_h2f(sc + (2 * tu + 1) * 64 + l);                                                  \
                }                                                                                                   \
            }                                                                                                       \
            if (CBLK == 2) {                                                                                        \
                TN_BUILD(E, b0)                                                                                     \
                T_BARRIER();                                                                                        \
                _Pragma("unroll") for (uint j = 0; j < (RPL); j++) {                                                \
                    TN_BLOCK(E, SC, cu[j], 0, b0, 0, 0)                                                             \
                    TN_BLOCK(E, SC, cu[j], 208, b0 + 1, 1, 1)                                                       \
                }                                                                                                   \
                T_BARRIER();                                                                                        \
            } else {                                                                                                \
                TN_BUILD(E, b0)                                                                                     \
                T_BARRIER();                                                                                        \
                _Pragma("unroll") for (uint j = 0; j < (RPL); j++) TN_BLOCK(E, SC, cu[j], 0, b0, 0, 0)              \
                T_BARRIER();                                                                                        \
                TN_BUILD(E, b0 + 1)                                                                                 \
                T_BARRIER();                                                                                        \
                _Pragma("unroll") for (uint j = 0; j < (RPL); j++) {                                                \
                    /* (pinned: else the compiler works out block 1's 32 addresses before this build and keeps */   \
                    /* them in registers across it) */                                                              \
                    _Pragma("unroll") for (uint k = 6; k < 13; k++) T_FIX(cu[j][k]);                                \
                    TN_BLOCK(E, SC, cu[j], 208, b0 + 1, 0, 1)                                                       \
                }                                                                                                   \
                T_BARRIER();                                                                                        \
            }                                                                                                       \
        }                                                                                                           \
        _Pragma("unroll") for (uint j = 0; j < (RPL); j++) {                                                        \
            if (!live[j]) continue;                                                                                 \
            uint row = tile[j] * 64 + l;                                                                            \
            if (row >= rows) continue;                                                                              \
            _Pragma("unroll") for (uint t = 0; t < (NT); t++) {                                                     \
                global float* yp = y + ((ulong)(split > 1 ? part * (NT) + t : t)) * ypitch + row;                   \
                *yp = (split == 1 && acc) ? *yp + yacc[j][t] : yacc[j][t];                                          \
            }                                                                                                       \
        }                                                                                                           \
    }

// ---- 3. SWAR baseline ("t2s", pc/tern.py pack_t2s) ----------------------------------------------------------------
// Tiles of 128 rows; lane l owns rows A = l and B = 64 + l. Per tile and block of 128 columns: 4 runs of 64 uint4
// (16 words a lane); word k = columns 8k..8k+7, column 8k + i at bits 2i (row A) and 16 + 2i (row B), as t + 1 in
// 0..2. (w >> 2i) & 0x00030003 = the pair, times x8 (one scalar register) = two products per v_mad_i32_i24; the start
// value -xs * 65537 (xs = the block's sum of x8, from had_q8) turns sum (t + 1) x into sum t x in both fields
// (|sum| <= 2 * 127 * 128 = 32512). Scales: fp16 A | fp16 B a word. A group = WAVES waves on one tile, wave w taking
// blocks w, w + WAVES, ...; split-K as TERN_MV (y + (part * NT + t) * ypitch).
#define TERN_SWAR(NAME, NT, WAVES)                                                                                 \
    kernel __attribute__((reqd_work_group_size(64 * (WAVES), 1, 1) T_KATTR))                                        \
    void NAME(global const t_uint4* restrict wq, global const uint* restrict sc, global const uint* restrict x8,    \
              global const float* restrict dx, global const int* restrict xs, global float* restrict y,            \
              uint K, uint rows, uint split, uint ypitch, uint acc) {                                               \
        local float part_[(WAVES) * 2 * (NT) * 64];                                                                 \
        uint l = T_LID & 63, nb = K >> 7, xw = K >> 2;                                                              \
        uint wv = T_UNIFORM(T_LID >> 6);                                                                            \
        uint tile = T_GID / split, sp = T_GID % split;                                                              \
        float accA[NT], accB[NT];                                                                                   \
        _Pragma("unroll") for (uint t = 0; t < (NT); t++) accA[t] = accB[t] = 0.0f;                                \
        for (uint b = sp * (WAVES) + wv; b < nb; b += (WAVES) * split) {                                            \
            global const t_uint4* wb = wq + ((ulong)tile * nb + b) * 256 + l;                                       \
            global const ushort* scp = (global const ushort*)(sc + ((ulong)tile * nb + b) * 64 + l);               \
            float dA = t_h2f(scp), dB = t_h2f(scp + 1);                                                             \
            int a[NT];                                                                                              \
            _Pragma("unroll") for (uint t = 0; t < (NT); t++) a[t] = -xs[t * nb + b] * 65537;                      \
            /* four runs of 32 columns, not unrolled: 32 x8 values a run fit in scalar registers (128 would spill) */ \
            _Pragma("unroll 1") for (uint r = 0; r < 4; r++) {                                                      \
                t_uint4 qv = wb[r * 64];                                                                            \
                uint ws[4] = {qv.x, qv.y, qv.z, qv.w};                                                              \
                _Pragma("unroll") for (uint k = 0; k < 4; k++) {                                                    \
                    _Pragma("unroll") for (uint q = 0; q < 2; q++) {                                                \
                        int xv[NT][4];                                                                              \
                        _Pragma("unroll") for (uint t = 0; t < (NT); t++) {                                         \
                            uint xwd = x8[t * xw + b * 32 + 8 * r + 2 * k + q];                                     \
                            _Pragma("unroll") for (uint i = 0; i < 4; i++) xv[t][i] = ((int)(xwd << (24 - 8 * i))) >> 24; \
                        }                                                                                           \
                        _Pragma("unroll") for (uint i = 0; i < 4; i++) {                                            \
                            int p = (int)((ws[k] >> (2 * (4 * q + i))) & 0x00030003u);                              \
                            _Pragma("unroll") for (uint t = 0; t < (NT); t++) T_MAD24_V(a[t], p, xv[t][i]);        \
                        }                                                                                           \
                    }                                                                                               \
                }                                                                                                   \
            }                                                                                                       \
            _Pragma("unroll") for (uint t = 0; t < (NT); t++) {                                                     \
                int lo = (int)((uint)a[t] & 0xFFFFu) - (int)(((uint)a[t] & 0x8000u) << 1);                          \
                int hi = (int)((uint)a[t] - (uint)lo) >> 16;                                                        \
                float d = dx[t * nb + b];                                                                           \
                accA[t] += (float)lo * (dA * d);                                                                    \
                accB[t] += (float)hi * (dB * d);                                                                    \
            }                                                                                                       \
        }                                                                                                           \
        _Pragma("unroll") for (uint t = 0; t < (NT); t++) {                                                         \
            part_[(wv * 2 * (NT) + 2 * t) * 64 + l] = accA[t];                                                      \
            part_[(wv * 2 * (NT) + 2 * t + 1) * 64 + l] = accB[t];                                                  \
        }                                                                                                           \
        T_FENCE_ALL();                                                                                              \
        if (wv == 0) {                                                                                              \
            _Pragma("unroll") for (uint t = 0; t < (NT); t++) {                                                     \
                float ra = 0.0f, rb = 0.0f;                                                                         \
                for (uint k = 0; k < (WAVES); k++) {                                                                \
                    ra += part_[(k * 2 * (NT) + 2 * t) * 64 + l];                                                   \
                    rb += part_[(k * 2 * (NT) + 2 * t + 1) * 64 + l];                                               \
                }                                                                                                   \
                global float* yt = y + ((ulong)(split > 1 ? sp * (NT) + t : t)) * ypitch + tile * 128 + l;         \
                if (tile * 128 + l < rows) yt[0] = (split == 1 && acc) ? yt[0] + ra : ra;                           \
                if (tile * 128 + 64 + l < rows) yt[64] = (split == 1 && acc) ? yt[64] + rb : rb;                    \
            }                                                                                                       \
        }                                                                                                           \
    }

// ---- 4. split-K sums ------------------------------------------------------------------------------------------
// y[t * ypitch + i] (+)= sum over s < split of yp[(s * nt + t) * ypitch + i], for i < rows, t < nt.
kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void tern_sum(global const float* restrict yp, global float* restrict y, uint rows, uint nt, uint split,
              uint ypitch, uint acc) {
    uint i = T_GID * 256 + T_LID;
    if (i >= rows * nt) return;
    uint t = i / rows, r = i % rows;
    float s = 0.0f;
    for (uint k = 0; k < split; k++) s += yp[((ulong)k * nt + t) * ypitch + r];
    global float* d = y + (ulong)t * ypitch + r;
    *d = acc ? *d + s : s;
}

// ---- 5. a coarse lm_head: 1-bit rows, the best K candidates ---------------------------------------------------------
// The vocabulary's rare rows can stay in GPU memory in a coarse form: one bit per weight (+1 / -1) over the first D
// columns of the rotated input (the Hadamard rotation spreads the energy evenly, so any D columns act as a random
// projection) and a scale per row. Their scores only choose candidates: when one is close enough to the best exact
// logit, the engine reads those few exact rows from the disk and decides with them.
//   t1_planes: x8 + dx -> the input as integers of one scale for the whole vector (int8, or int4 with np = 4), in bit
//              planes: planes[w * np + b] = bit b (two's complement) of the 32 values of columns 32w .. 32w + 31;
//              pinfo = {sg, sum}: x ~ sg * xq, sum = the sum of xq. One group of 256 threads.
//   t1_mv:     score[row] = alpha[row] * sg * sum_k s_k xq_k with s = +1 (bit set) / -1: per word of 32 weights and
//              plane, v_and + v_bcnt (0.5 VALU a weight with 8 planes, 0.25 with 4); no LDS. Rows in tiles of 64,
//              lane l = row; per tile and 128 columns, 64 x uint4 (the row's 4 words). alpha: fp16 per row.
//              Groups of WAVES waves, one tile a wave: groups = ceil(tiles / WAVES).
//   t1_topk:   the best k (<= 16) of n values: group g takes [g * seg, (g + 1) * seg), each thread keeps its best 16,
//              then k rounds of a group argmax; writes (value, index) to ov / oi + g * k. Ties: the lower index.
//              Two passes: G groups over the scores, then one group over the G * k candidates (idx_in = the first
//              pass's indices). Missing candidates: -inf and index 0xFFFFFFFF.

#ifdef __AMDGCN__
#define T_POPC(x) ((uint)__builtin_popcount(x))
#define T_NEG_INF (-__builtin_inff())
#define T_ALWAYS __attribute__((always_inline))
#else
#define T_POPC(x) popcount((uint)(x))
#define T_NEG_INF (-INFINITY)
#define T_ALWAYS
#endif

kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void t1_planes(global const uint* restrict x8, global const float* restrict dx, global uint* restrict planes,
               global float* restrict pinfo, uint D, uint np) {
    local float red[256];
    local int redi[256];
    uint t = T_LID;
    float m = 0.0f;
    for (uint b = t; b < (D >> 7); b += 256) m = t_fmax(m, dx[b]);
    red[t] = m;
    T_FENCE_ALL();
    for (uint s = 128; s > 0; s >>= 1) {
        if (t < s) red[t] = t_fmax(red[t], red[t + s]);
        T_FENCE_ALL();
    }
    float dmax = red[0];
    int qmax = np == 8 ? 127 : 7;
    float sg = dmax * 127.0f / (float)qmax;
    int sum = 0;
    for (uint w = t; w < (D >> 5); w += 256) {
        float ratio = sg > 0.0f ? dx[w >> 2] / sg : 0.0f;
        uint pl[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (uint i = 0; i < 8; i++) {
            uint d = x8[w * 8 + i];
            for (uint j = 0; j < 4; j++) {
                int x = ((int)(d << (24 - 8 * j))) >> 24;
                int q = (int)t_rint((float)x * ratio);
                q = q > qmax ? qmax : (q < -qmax - 1 ? -qmax - 1 : q);
                sum += q;
                for (uint b = 0; b < 8; b++)
                    if (b < np) pl[b] |= (uint)((q >> b) & 1) << (4 * i + j);
            }
        }
        for (uint b = 0; b < 8; b++)
            if (b < np) planes[w * np + b] = pl[b];
    }
    redi[t] = sum;
    T_FENCE_ALL();
    for (uint s = 128; s > 0; s >>= 1) {
        if (t < s) redi[t] += redi[t + s];
        T_FENCE_ALL();
    }
    if (t == 0) {
        pinfo[0] = sg;
        pinfo[1] = (float)redi[0];
    }
}

static inline T_ALWAYS void t1_mv_body(global const t_uint4* restrict w, global const ushort* restrict alpha,
                                       global const uint* restrict planes, global const float* restrict pinfo,
                                       global float* restrict score, uint D, uint rows, uint ntiles, const uint NP,
                                       const uint WAVES) {
    uint l = T_LID & 63;
    uint wv = T_UNIFORM(T_LID >> 6);
    uint tile = T_UNIFORM(T_GID * WAVES + wv);
    if (tile >= ntiles) return;
    uint nq = D >> 7;
    global const t_uint4* wp = w + (ulong)tile * nq * 64 + l;
    uint acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint q = 0; q < nq; q++) {
        t_uint4 v = wp[(ulong)q * 64];
        uint ws[4] = {v.x, v.y, v.z, v.w};
        global const uint* pp = planes + q * 4 * NP;        /* the same for the whole wave: scalar loads */
        _Pragma("unroll") for (uint k = 0; k < 4; k++) {
            _Pragma("unroll") for (uint b = 0; b < NP; b++) acc[b] += T_POPC(ws[k] & pp[k * NP + b]);
        }
    }
    int pos = 0;
    _Pragma("unroll") for (uint b = 0; b + 1 < NP; b++) pos += (int)(acc[b] << b);
    pos -= (int)(acc[NP - 1] << (NP - 1));                   /* the sign plane */
    float total = 2.0f * (float)pos - pinfo[1];              /* sum s q = 2 sum_{bit set} q - sum q */
    uint row = tile * 64 + l;
    if (row < rows) score[row] = t_h2f(alpha + row) * pinfo[0] * total;
}

#define T1_MV(NAME, NP, WAVES)                                                                                      \
    kernel __attribute__((reqd_work_group_size(64 * (WAVES), 1, 1)))                                                \
    void NAME(global const t_uint4* restrict w, global const ushort* restrict alpha, global const uint* restrict planes, \
              global const float* restrict pinfo, global float* restrict score, uint D, uint rows, uint ntiles) {   \
        t1_mv_body(w, alpha, planes, pinfo, score, D, rows, ntiles, NP, WAVES);                                     \
    }

#define T_KMAX 16

kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void t1_topk(global const float* restrict vals, global const uint* restrict idx_in, uint n, uint seg, uint k,
             global float* restrict ov, global uint* restrict oi) {
    local float rv[256];
    local uint rx[256], rt[256];
    uint t = T_LID, g = T_GID;
    uint start = g * seg, end = start + seg < n ? start + seg : n;
    float bv[T_KMAX];
    uint bi[T_KMAX];
    _Pragma("unroll") for (uint s = 0; s < T_KMAX; s++) {
        bv[s] = T_NEG_INF;
        bi[s] = 0xFFFFFFFFu;
    }
    float mn = T_NEG_INF;
    uint mslot = 0;
    for (uint i = start + t; i < end; i += 256) {
        float v = vals[i];
        if (v > mn) {                                    /* replace the worst kept one (no dynamic indexing) */
            _Pragma("unroll") for (uint s = 0; s < T_KMAX; s++) {
                if (s == mslot) {
                    bv[s] = v;
                    bi[s] = i;
                }
            }
            mn = bv[0];
            mslot = 0;
            _Pragma("unroll") for (uint s = 1; s < T_KMAX; s++) {
                if (bv[s] < mn || (bv[s] == mn && bi[s] > bi[mslot])) {
                    mn = bv[s];
                    mslot = s;
                }
            }
        }
    }
    for (uint r = 0; r < k; r++) {
        float best = bv[0];
        uint bslot = 0;
        _Pragma("unroll") for (uint s = 1; s < T_KMAX; s++) {
            if (bv[s] > best || (bv[s] == best && bi[s] < bi[bslot])) {
                best = bv[s];
                bslot = s;
            }
        }
        uint bidx = 0xFFFFFFFFu;
        _Pragma("unroll") for (uint s = 0; s < T_KMAX; s++) if (s == bslot) bidx = bi[s];
        rv[t] = best;
        rx[t] = bidx;
        rt[t] = t;
        T_FENCE_ALL();
        for (uint s = 128; s > 0; s >>= 1) {
            if (t < s && (rv[t + s] > rv[t] || (rv[t + s] == rv[t] && rx[t + s] < rx[t]))) {
                rv[t] = rv[t + s];
                rx[t] = rx[t + s];
                rt[t] = rt[t + s];
            }
            T_FENCE_ALL();
        }
        float wvv = rv[0];
        uint wx = rx[0], wt = rt[0];
        if (t == wt) {
            _Pragma("unroll") for (uint s = 0; s < T_KMAX; s++) {
                if (s == bslot) {
                    bv[s] = T_NEG_INF;
                    bi[s] = 0xFFFFFFFFu;
                }
            }
        }
        if (t == 0) {
            ov[g * k + r] = wvv;
            oi[g * k + r] = (wx != 0xFFFFFFFFu && idx_in) ? idx_in[wx] : wx;
        }
        T_FENCE_ALL();
    }
}

// Candidates by threshold: the rows of score[0..n) at or above thr[0] - slack, appended to out (at most maxc; *cnt =
// how many passed, even past maxc: the caller zeroes it first). thr[0] = e.g. the best resident exact logit. Works on
// any score buffer (t1_mv, or a tmv run over a few columns). The order of out depends on the atomics: sort it.
#ifdef __AMDGCN__
#define T_ATOMIC_INC(p) __atomic_fetch_add((p), 1u, __ATOMIC_RELAXED)
#else
#define T_ATOMIC_INC(p) atomic_inc(p)
#endif

kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void t1_select(global const float* restrict score, uint n, global const float* restrict thr, float slack,
               global uint* cnt, global uint* restrict out, uint maxc) {
    uint i = T_GID * 256 + T_LID;
    if (i >= n || !(score[i] >= thr[0] - slack)) return;
    uint j = T_ATOMIC_INC(cnt);
    if (j < maxc) out[j] = i;
}

#endif
