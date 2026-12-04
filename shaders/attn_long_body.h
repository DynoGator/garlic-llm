// The body of the long-context attention kernels (attn_long.h), included twice:
//   ATQ_BODY_WIN 0: atq_body, the cache in blocks of TQ_SEQ positions, no window (it expands to the very text the
//                   kernels of the 9B were built from, so their code stays the same to the byte);
//   ATQ_BODY_WIN 1: atq_body_w, blocks of `seq` positions or a ring (split 0), and a window of `win` (attn_long.h).
#if ATQ_BODY_WIN
#define ATQ_BODY_FN atq_body_w
#define ATQ_BODY_ARGS , uint seq, uint win
#define ATQ_SQ seq
#define ATQ_BLK(c, p) ((global void*)((global uchar*)(c) + (ulong)((p) / seq) * split))
#define ATQ_T0 (win && pos + 1 > win ? (pos + 1 - win) / ATT_BLOCK : 0) +   /* the first tile a row sees */
#define ATQ_OKW && (!win || p + win > pos + r0 + a)
#else
#define ATQ_BODY_FN atq_body
#define ATQ_BODY_ARGS
#define ATQ_SQ TQ_SEQ
#define ATQ_BLK(c, p) TQ_AT(c, p)
#define ATQ_T0
#define ATQ_OKW
#endif

// group = ((chunk * n_kv + kv) * row groups + row group) * head groups + head group
static inline __attribute__((always_inline)) void ATQ_BODY_FN(const uint NR, const uint NH, const uint KB,
        const uint VB, local float* cb,
        local float* wt, local float* red, local int* flag, global const float* restrict q, uint ldq,
        global const uint* restrict kcache, global const uchar* restrict vcache, global float* restrict part,
        global const float* restrict tq, uint pos, uint nrows, uint n_heads, uint n_kv, float scale, ulong split,
        uint tpc, uint nch ATQ_BODY_ARGS) {
    const uint NV = NR * NH;
    uint lane = LID;
    uint gq = n_heads / n_kv, hgn = gq / NH, rgn = (nrows + NR - 1) / NR;
    uint g = GID;
    uint hgi = g % hgn;
    g /= hgn;
    uint rgi = g % rgn;
    g /= rgn;
    uint kv = g % n_kv, c = g / n_kv;
    uint r0 = rgi * NR, nr = nrows - r0 < NR ? nrows - r0 : NR;
    uint h0 = kv * gq + hgi * NH;
    uint n_end = pos + r0 + nr;                        // this wave's rows see positions [0, n_end)
    uint tiles = (n_end + ATT_BLOCK - 1) / ATT_BLOCK;
    uint t0 = ATQ_T0 c * tpc, t1 = t0 + tpc < tiles ? t0 + tpc : tiles;

    const uint KW = ATQ_KW(KB), VBY = ATQ_VBY(VB);
    if (lane < 16) cb[lane] = tq[lane];                                   // k levels
    else if (lane < 32) cb[lane] = tq[ATQ_VLEV(KB, VB) + lane - 16];     // v levels
    BARRIER();
    uint qo[ATQ_MAXV];                                  // q of row r0 + a, head h0 (rows past nrows: the last one)
    for (uint a = 0; a < NR; a++) qo[a] = ATQ_UI((r0 + (a < nr ? a : nr - 1)) * ldq + h0 * TQ_D);
    // scores in natural units as attn_part_tq (q . k * scale * ks: scale = 1 / 16 is exact), base 2 only for the
    // difference to the max: one rounding at the size of a score, as there

    float o[ATQ_MAXV][4], m[ATQ_MAXV];
    float lsum = 0.0f;
    for (uint j = 0; j < NV; j++) {
        m[j] = -ATQ_BIG;
        for (uint d = 0; d < 4; d++) o[j][d] = 0.0f;
    }
    for (uint t = t0; t < t1; t++) {
        uint p0 = t * ATT_BLOCK, lp0 = p0 % ATQ_SQ, cnt = n_end - p0 < ATT_BLOCK ? n_end - p0 : ATT_BLOCK;
        global const uint* kc = (global const uint*)ATQ_BLK(kcache, p0);
        global const uchar* vc = (global const uchar*)ATQ_BLK(vcache, p0);
        uint pl = lane < cnt ? lane : cnt - 1, p = p0 + lane;

        // scores (lane = position): dims in order, four at a time; the words of 8 indices requested four ahead.
        // q of those 4 dims in scalar registers (16-byte loads): the loop is not unrolled so that the compiler
        // does not gather the q of more dims at once (it would spill them). As in attn_part_tq, each block of 64
        // dims is summed on its own, times ks * scale, and the four added in order (scale = 1 / 16 is exact, so
        // these are attn_part_tq's scores to the bit).
        global const float* ksc = (global const float*)(kc + (ulong)n_kv * KW * ATQ_SQ);
        global const float* vsc = (global const float*)(vc + (ulong)ATQ_SQ * n_kv * VBY);
        float ks = ksc[(ulong)kv * ATQ_SQ + lp0 + pl] * scale;
        float vs = vsc[(ulong)(lp0 + pl) * n_kv + kv];
        float s[ATQ_MAXV];
        global const uint* kw = kc + (ulong)kv * KW * ATQ_SQ + lp0 + pl;
        if (KB == 4 || KB == 2) {   // a word holds 8 (4-bit) or 16 (2-bit) dims; requested four words ahead
            const uint KDW = 32 / KB, HF = KDW / 4;            // dims per word, groups of 4 dims per word
            uint wr[4];
#pragma unroll
            for (uint k = 0; k < 4; k++) wr[k] = kw[k * ATQ_SQ];
#pragma unroll 1
            for (uint g = 0; g < 4; g++) {                     // block of 64 dims
                float bs[ATQ_MAXV];
                for (uint j = 0; j < NV; j++) bs[j] = 0.0f;
#pragma unroll 1
                for (uint i = g * 64 / KDW; i < (g + 1) * 64 / KDW; i += 4) {
#pragma unroll
                    for (uint k = 0; k < 4; k++) {
#pragma unroll 1
                        for (uint hf = 0; hf < HF; hf++) {
                            uint wh = wr[k] >> (4 * KB * hf);
                            float kf[4];
#pragma unroll
                            for (uint e = 0; e < 4; e++) kf[e] = cb[(wh >> (KB * e)) & ((1u << KB) - 1)];
                            uint d0 = KDW * (i + k) + 4 * hf;
                            for (uint a = 0; a < NR; a++)
                                for (uint b = 0; b < NH; b++) {
                                    atq_f4 qv = *(global const atq_f4*)(q + qo[a] + b * TQ_D + d0);
                                    float acc = bs[a * NH + b];
                                    acc += qv.x * kf[0];
                                    acc += qv.y * kf[1];
                                    acc += qv.z * kf[2];
                                    acc += qv.w * kf[3];
                                    bs[a * NH + b] = acc;
                                }
                        }
                        uint in = i + 4 + k < KW ? i + 4 + k : KW - 1;   // the word four ahead, same slot
                        wr[k] = kw[in * ATQ_SQ];
                    }
                }
                for (uint j = 0; j < NV; j++) s[j] = g ? s[j] + bs[j] * ks : bs[j] * ks;
            }
        } else {                    // 3-bit: 3 words a chunk of 32 dims, its 8 groups of 4 dims at bits 12 gr
            uint w0 = kw[0], w1 = kw[ATQ_SQ], w2 = kw[2 * ATQ_SQ];
#pragma unroll 1
            for (uint g = 0; g < 4; g++) {                     // block of 64 dims: 2 chunks
                float bs[ATQ_MAXV];
                for (uint j = 0; j < NV; j++) bs[j] = 0.0f;
#pragma unroll 1
                for (uint ch = 2 * g; ch < 2 * g + 2; ch++) {
                    uint nx = ch + 1 < 8 ? 3 * (ch + 1) : 21;  // the next chunk's words, each after its last use
#pragma unroll
                    for (uint gr = 0; gr < 8; gr++) {
                        if (ATQ_OPAQUE()) {
                            uint bit = 12 * gr, lo = bit < 32 ? w0 : bit < 64 ? w1 : w2, hi = bit < 32 ? w1 : w2;
                            uint x = ATQ_ALIGN(hi, lo, bit & 31);
                            float kf[4];
#pragma unroll
                            for (uint e = 0; e < 4; e++) kf[e] = cb[(x >> (3 * e)) & 7];
                            uint d0 = 32 * ch + 4 * gr;
                            for (uint a = 0; a < NR; a++)
                                for (uint b = 0; b < NH; b++) {
                                    atq_f4 qv = *(global const atq_f4*)(q + qo[a] + b * TQ_D + d0);
                                    float acc = bs[a * NH + b];
                                    acc += qv.x * kf[0];
                                    acc += qv.y * kf[1];
                                    acc += qv.z * kf[2];
                                    acc += qv.w * kf[3];
                                    bs[a * NH + b] = acc;
                                }
                        }
                        if (gr == 2) w0 = kw[(ulong)nx * ATQ_SQ];
                        if (gr == 5) w1 = kw[(ulong)(nx + 1) * ATQ_SQ];
                        if (gr == 7) w2 = kw[(ulong)(nx + 2) * ATQ_SQ];
                    }
                }
                for (uint j = 0; j < NV; j++) s[j] = g ? s[j] + bs[j] * ks : bs[j] * ks;
            }
        }
        int need = 0;
        for (uint j = 0; j < NV; j++) {
            uint a = j / NH;
            int ok = a < nr && p <= pos + r0 + a ATQ_OKW;
            s[j] = ok ? s[j] : -ATQ_BIG;
            need |= s[j] > m[j] + ATQ_SLACK;
        }

        // the running max: moved only when some score passes it by more than ATQ_SLACK (always in a chunk's first tile)
        if (lane == 0) *flag = 0;
        BARRIER();
        if (need) *flag = 1;
        BARRIER();
        uint any = ATQ_UI(*flag);
        BARRIER();
        if (any) {
            for (uint j = 0; j < NV; j++) {
                float mn = ATQ_UF(__builtin_fmaxf(m[j], atq_wmax(red, s[j])));
                float al = ATQ_EXP2((m[j] - mn) * LOG2E);
                for (uint d = 0; d < 4; d++) o[j][d] *= al;
                if (lane == 0) cb[32 + j] = al;
                m[j] = mn;
            }
            BARRIER();
            if ((lane >> 2) < NV) lsum *= cb[32 + (lane >> 2)];
            BARRIER();
        }
        // weights; the sums (a quarter of a vector per lane); then the weights times the value scale
        float e[ATQ_MAXV];
        for (uint j = 0; j < NV; j++) {
            e[j] = s[j] > -ATQ_BIG ? ATQ_EXP2((s[j] - m[j]) * LOG2E) : 0.0f;
            wt[j * ATT_BLOCK + lane] = e[j];
        }
        BARRIER();
        if ((lane >> 2) < NV) {
            local const float* ws = wt + (lane >> 2) * ATT_BLOCK + (lane & 3) * 16;
            float ls = 0.0f;
            for (uint k = 0; k < 16; k++) ls += ws[k];
            lsum += ls;
        }
        BARRIER();
        for (uint j = 0; j < NV; j++) wt[j * ATT_BLOCK + lane] = e[j] * vs;
        BARRIER();

        // values (lane = dims 4 lane .. 4 lane + 3); past the end the weights are 0 and the position the last one
        uint vst = n_kv * VBY, cl = cnt - 1;   // bytes from a position to the next
        global const uchar* vrec = vc + (ulong)lp0 * vst + kv * VBY;
        if (VB == 4) {
            global const ushort* vp = (global const ushort*)vrec + lane;
            uint vs2 = vst / 2;
            uint ur[4];
#pragma unroll
            for (uint k = 0; k < 4; k++) ur[k] = vp[ATQ_UI((k < cnt ? k : cl) * vs2)];
#pragma unroll 1
            for (uint jj = 0; jj < ATT_BLOCK; jj += 4) {
#pragma unroll
                for (uint k = 0; k < 4; k += 2) {
                    float v0[4], v1[4];
                    for (uint d = 0; d < 4; d++) {
                        v0[d] = cb[16 + ((ur[k] >> (4 * d)) & 15)];
                        v1[d] = cb[16 + ((ur[k + 1] >> (4 * d)) & 15)];
                    }
                    uint n0 = jj + 4 + k, n1 = n0 + 1;   // the positions four ahead, same slots
                    ur[k] = vp[ATQ_UI((n0 < cnt ? n0 : cl) * vs2)];
                    ur[k + 1] = vp[ATQ_UI((n1 < cnt ? n1 : cl) * vs2)];
                    for (uint j = 0; j < NV; j++) {
                        atq_f2 w2 = *(local const atq_f2*)(wt + j * ATT_BLOCK + jj + k);
                        for (uint d = 0; d < 4; d++) o[j][d] += w2.x * v0[d];
                        for (uint d = 0; d < 4; d++) o[j][d] += w2.y * v1[d];
                    }
                }
            }
        } else {   // 3-bit: the two words that hold bits 12 lane .. 12 lane + 11 of the position's string, two
                   // positions ahead (two words each: four ahead would take 8 more registers)
            global const uint* vp = (global const uint*)vrec + ((12 * lane) >> 5);
            uint sh = (12 * lane) & 31, vs4 = vst / 4;
            uint o0 = 0, o1 = ATQ_UI((1 < cnt ? 1 : cl) * vs4);
            uint l0 = vp[o0], h0 = vp[o0 + 1], l1 = vp[o1], h1 = vp[o1 + 1];
#pragma unroll 1
            for (uint jj = 0; jj < ATT_BLOCK; jj += 2) {
                uint x0 = ATQ_ALIGN(h0, l0, sh), x1 = ATQ_ALIGN(h1, l1, sh);
                float v0[4], v1[4];
                for (uint d = 0; d < 4; d++) {
                    v0[d] = cb[16 + ((x0 >> (3 * d)) & 7)];
                    v1[d] = cb[16 + ((x1 >> (3 * d)) & 7)];
                }
                uint n0 = jj + 2, n1 = n0 + 1;   // the positions two ahead, same slots
                o0 = ATQ_UI((n0 < cnt ? n0 : cl) * vs4), o1 = ATQ_UI((n1 < cnt ? n1 : cl) * vs4);
                l0 = vp[o0], h0 = vp[o0 + 1], l1 = vp[o1], h1 = vp[o1 + 1];
                for (uint j = 0; j < NV; j++) {
                    atq_f2 w2 = *(local const atq_f2*)(wt + j * ATT_BLOCK + jj);
                    for (uint d = 0; d < 4; d++) o[j][d] += w2.x * v0[d];
                    for (uint d = 0; d < 4; d++) o[j][d] += w2.y * v1[d];
                }
            }
        }
        BARRIER();
    }

    // the sums of the vectors (lanes 4 j .. 4 j + 3), then the results
    red[lane] = lsum;
    BARRIER();
    global float* pm = part + (ulong)n_heads * TQ_MAX_BLOCKS * TQ_D;
    global float* ps = pm + n_heads * TQ_MAX_BLOCKS;
    for (uint j = 0; j < NV; j++) {
        uint a = j / NH, b = j % NH;
        if (a < nr) {
            ulong slot = ((ulong)(r0 + a) * n_heads + h0 + b) * nch + c;
            global float* dst = part + slot * TQ_D + 4 * lane;
            for (uint d = 0; d < 4; d++) dst[d] = o[j][d];
            if (lane == 0) {
                pm[slot] = m[j];
                ps[slot] = (red[4 * j] + red[4 * j + 1]) + (red[4 * j + 2] + red[4 * j + 3]);
            }
        }
    }
}

#undef ATQ_BODY_FN
#undef ATQ_BODY_ARGS
#undef ATQ_SQ
#undef ATQ_BLK
#undef ATQ_T0
#undef ATQ_OKW
