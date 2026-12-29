#include <stdint.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include "AEEStdDef.h"
#include "HAP_perf.h"
#include "HAP_power.h"
#include "HAP_compute_res.h"
#include <hexagon_types.h>
#include "hvx_hexagon_protos.h"
#include "hmx_mit_kernels.h"
#include "hmx_prefill.h"

#define HMX_TILE_M 32U
#define HMX_TILE_N 64U
#define K_TILE     512U
#define VTCM_REQ   (2U * 1024U * 1024U)

typedef enum {
    LOCK_NONE = 0,
    LOCK_LEGACY = 1,
    LOCK_3 = 2,
    LOCK_4 = 3
} lock_kind_t;

static int g_pstate = 0;
static uint32_t g_ctx_id = 0;
static uint8_t *g_vtcm = NULL;
static lock_kind_t g_lkind = LOCK_NONE;

static lock_kind_t pick_lock_api(void) {
    unsigned int cap = 0;
    if (HAP_compute_res_query_capability(HAP_COMPUTE_RES_PREEMPTION_CAPABILITY, &cap) != AEE_SUCCESS)
        return LOCK_LEGACY;
    if (cap & HAP_COMPUTE_RES_HMX_LOCK4) return LOCK_4;
    if (cap & HAP_COMPUTE_RES_AUTONOMOUS_PREEMPTION) return LOCK_3;
    return LOCK_LEGACY;
}

static inline void hvx_copy_128(uint8_t *dst, const uint8_t *src, size_t bytes) {
    HVX_Vector *vd = (HVX_Vector *)dst;
    const HVX_Vector *vs = (const HVX_Vector *)src;
    size_t nvec = bytes >> 7;
    size_t i = 0;
    for (; i + 3 < nvec; i += 4) {
        HVX_Vector v0 = vs[i];
        HVX_Vector v1 = vs[i + 1];
        HVX_Vector v2 = vs[i + 2];
        HVX_Vector v3 = vs[i + 3];
        vd[i] = v0;
        vd[i + 1] = v1;
        vd[i + 2] = v2;
        vd[i + 3] = v3;
    }
    for (; i < nvec; i++) {
        vd[i] = vs[i];
    }
}

static inline void hvx_add_fp16_32x64(uint8_t *acc, const uint8_t *src) {
    HVX_Vector *va = (HVX_Vector *)acc;
    const HVX_Vector *vs = (const HVX_Vector *)src;
    for (int i = 0; i < 32; i++) {
        va[i] = Q6_Vhf_vadd_VhfVhf(va[i], vs[i]);
    }
}

static inline void hvx_store_rows_strided(__fp16 *dst, const uint8_t *src, uint32_t N, uint32_t nrows) {
    HVX_Vector *vd = (HVX_Vector *)dst;
    const HVX_Vector *vs = (const HVX_Vector *)src;
    uint32_t stride_v = N >> 6;
    for (uint32_t r = 0; r < nrows; r++) {
        vd[(size_t)r * stride_v] = vs[r];
    }
}

static inline void hvx_store_rows_strided_scaled(__fp16 *dst, const uint8_t *src, uint32_t N, uint32_t nrows, uint16_t gs_bits) {
    HVX_Vector *vd = (HVX_Vector *)dst;
    const HVX_Vector *vs = (const HVX_Vector *)src;
    uint32_t stride_v = N >> 6;
    HVX_Vector vg = Q6_Vh_vsplat_R(gs_bits);
    for (uint32_t r = 0; r < nrows; r++) {
        HVX_Vector v = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vs[r], vg));
        vd[(size_t)r * stride_v] = v;
    }
}

static inline void hvx_dequant_q4_tile_to_vtcm(uint8_t *vtcm_b, const uint8_t *src_q4) {
    const HVX_Vector *src = (const HVX_Vector *)src_q4;
    const HVX_Vector v_mask0f = Q6_V_vsplat_R(0x0F0F0F0F);

    for (int h = 0; h < 2; h++) {
        HVX_Vector *dst = (HVX_Vector *)(vtcm_b + (size_t)h * 32768U);
        for (int g = 0; g < 8; g++) {
            HVX_Vector v_sc = *src++;
            HVX_Vector v_bi = *src++;
            for (int q = 0; q < 8; q++) {
                HVX_Vector v_pack = *src++;
                HVX_Vector v_lo = Q6_V_vand_VV(v_pack, v_mask0f);
                HVX_Vector v_hi = Q6_Vub_vlsr_VubR(v_pack, 4);

                HVX_VectorPair w01 = Q6_Wuh_vunpack_Vub(v_lo);
                HVX_VectorPair w23 = Q6_Wuh_vunpack_Vub(v_hi);

                HVX_Vector f0 = Q6_Vhf_vcvt_Vuh(Q6_V_lo_W(w01));
                HVX_Vector f1 = Q6_Vhf_vcvt_Vuh(Q6_V_hi_W(w01));
                HVX_Vector f2 = Q6_Vhf_vcvt_Vuh(Q6_V_lo_W(w23));
                HVX_Vector f3 = Q6_Vhf_vcvt_Vuh(Q6_V_hi_W(w23));

                dst[0] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(f0, v_sc), v_bi));
                dst[1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(f1, v_sc), v_bi));
                dst[2] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(f2, v_sc), v_bi));
                dst[3] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(f3, v_sc), v_bi));
                dst += 4;
            }
        }
    }
}


/* ------------------------------------------------------------------ */
/* 2-bit (Q2) expert weights: same codebook as shaders/moe_gate_up_silu_q2.comp
 *   code b: mag = (b&1) ? 3.9342 : 1.0772 ; sign = (b&2) ? -1 : +1
 * In fp16 (what the HMX consumes): 0x43de = 3.93359375, 0x3c4f = 1.0771484375. */
static inline uint16_t q2_code_to_fp16(uint32_t b) {
    uint16_t mag = (b & 1u) ? 0x43deu : 0x3c4fu;
    return (uint16_t)(mag ^ ((b & 2u) ? 0x8000u : 0u));
}

/*
 * Dequantize one 512x64 tile of 2-bit weights into the same HMX B-tile layout
 * the Q4 path produces (proved by the Q4 dequant):
 *   half h (32 n-cols) -> 32768 bytes at vtcm_b + h*32768;
 *   inside a half, vector index (16*t + j) holds, for k-tile t (32 k) and
 *   k-pair j, the 32 n-values x 2 k-values as 64 fp16 halfwords:
 *   [n0 k0, n0 k1, n1 k0, n1 k1, ...].
 * src_q2: 8192 bytes = 64 rows (n) x 128 bytes (32 uint32 = 512 codes, k-major).
 */
static void hvx_dequant_q2_tile_to_vtcm(uint8_t *vtcm_b, const uint8_t *src_q2) {
    for (uint32_t h = 0; h < 2u; h++) {
        uint8_t *dst_h = vtcm_b + (size_t)h * 32768u;
        for (uint32_t nl = 0; nl < 32u; nl++) {
            const uint32_t *row = (const uint32_t *)(src_q2 + (size_t)(h * 32u + nl) * 128u);
            for (uint32_t kp = 0; kp < 256u; kp++) {
                uint32_t w = row[kp >> 3];
                uint32_t sh = (kp & 7u) * 4u;
                uint16_t v0 = q2_code_to_fp16((w >> sh) & 3u);
                uint16_t v1 = q2_code_to_fp16((w >> (sh + 2u)) & 3u);
                uint8_t *slot = dst_h + (size_t)kp * 128u + (size_t)nl * 4u;
                *(uint32_t *)slot = (uint32_t)v0 | ((uint32_t)v1 << 16);
            }
        }
    }
}

/*
 * Scaled Q2 dequant, tile = 16384 bytes (see hmx_prefill.idl gemm_q2s):
 *   0..8191 weights: per half h, group g (16 k), 128 B at h*4096+g*128;
 *     halfword 2n+kk = 8 codes for k=16g+2kp+kk at bits 2kp.
 *   8192..16383 fp16 scales: same h,g,n,kk indexing.
 * Output vector index 8g+kp, halfword 2n+kk.
 */
static void hvx_dequant_q2_tile_to_vtcm_scaled(uint8_t *vtcm_b, const uint8_t *src_q2s) {
    for (uint32_t h = 0; h < 2u; h++) {
        uint8_t *dst_h = vtcm_b + (size_t)h * 32768u;
        const uint16_t *wt = (const uint16_t *)(src_q2s + (size_t)h * 4096u);
        const uint16_t *st = (const uint16_t *)(src_q2s + 8192u + (size_t)h * 4096u);
        for (uint32_t g = 0; g < 32u; g++) {
            for (uint32_t kp = 0; kp < 8u; kp++) {
                uint16_t *slot = (uint16_t *)(dst_h + (size_t)(8u * g + kp) * 128u);
                for (uint32_t n = 0; n < 32u; n++) {
                    for (uint32_t kk = 0; kk < 2u; kk++) {
                        uint16_t hw = wt[g * 64u + 2u * n + kk];
                        uint16_t s = st[g * 64u + 2u * n + kk];
                        uint16_t c = q2_code_to_fp16((hw >> (2u * kp)) & 3u);
                        __fp16 f, sh;
                        memcpy(&f, &c, 2);
                        memcpy(&sh, &s, 2);
                        f = (__fp16)(f * sh);
                        uint16_t o;
                        memcpy(&o, &f, 2);
                        slot[2u * n + kk] = o;
                    }
                }
            }
        }
    }
}

/* Vectorized: vlut4 decodes 64 halfwords (8 codes each) at a time. */
static __attribute__((noinline)) void hvx_dequant_q2_tile_to_vtcm_scaled_vec(uint8_t *vtcm_b, const uint8_t *src_q2s) {
    const uint64_t cb64 = (uint64_t)0x3c4fu | ((uint64_t)0x43deu << 16)
                        | ((uint64_t)0xbc4fu << 32) | ((uint64_t)0xc3deu << 48);
    for (uint32_t h = 0; h < 2u; h++) {
        HVX_Vector *dst_h = (HVX_Vector *)(vtcm_b + (size_t)h * 32768u);
        const HVX_Vector *wt = (const HVX_Vector *)(src_q2s + (size_t)h * 4096u);
        const HVX_Vector *st = (const HVX_Vector *)(src_q2s + 8192u + (size_t)h * 4096u);
        for (uint32_t g = 0; g < 32u; g++) {
            HVX_Vector t = wt[g];
            HVX_Vector sc = st[g];
            for (uint32_t k = 0; k < 8u; k++) {
                HVX_Vector idx = Q6_Vh_vlut4_VuhPh(t, cb64);
                HVX_Vector r = Q6_Vhf_vmpy_VhfVhf(idx, sc);
                dst_h[8u * g + (7u - k)] = r;
                t = Q6_Vh_vasl_VhR(t, 2);
            }
        }
    }
}

/* Second-generation dequant: same vlut4 decode, but
 *  - plain fp16 multiply (vmpy_hf) instead of qf16 vmpy + vconv (one less op
 *    per vector; same round-to-nearest result),
 *  - the 8 kp shifts are computed as a tree so the vlut4s do not serialize on
 *    one shift chain,
 *  - two groups are in flight so the scale/weight vmem loads overlap.
 * Bit-identical output to hvx_dequant_q2_tile_to_vtcm_scaled_vec. */
static __attribute__((noinline)) void hvx_dequant_q2_tile_to_vtcm_scaled_vec2(uint8_t *vtcm_b, const uint8_t *src_q2s) {
    const uint64_t cb64 = (uint64_t)0x3c4fu | ((uint64_t)0x43deu << 16)
                        | ((uint64_t)0xbc4fu << 32) | ((uint64_t)0xc3deu << 48);
    for (uint32_t h = 0; h < 2u; h++) {
        HVX_Vector *dst_h = (HVX_Vector *)(vtcm_b + (size_t)h * 32768u);
        const HVX_Vector *wt = (const HVX_Vector *)(src_q2s + (size_t)h * 4096u);
        const HVX_Vector *st = (const HVX_Vector *)(src_q2s + 8192u + (size_t)h * 4096u);
        for (uint32_t g = 0; g < 32u; g += 2u) {
            HVX_Vector ta = wt[g], tb = wt[g + 1u];
            HVX_Vector sa = st[g], sb = st[g + 1u];
            HVX_Vector *da = dst_h + 8u * g;
            HVX_Vector *db = da + 8u;
            /* all 7 shifts independent (different immediates, depth 1) */
            HVX_Vector a1 = Q6_Vh_vasl_VhR(ta, 2);
            HVX_Vector a2 = Q6_Vh_vasl_VhR(ta, 4);
            HVX_Vector a3 = Q6_Vh_vasl_VhR(ta, 6);
            HVX_Vector a4 = Q6_Vh_vasl_VhR(ta, 8);
            HVX_Vector a5 = Q6_Vh_vasl_VhR(ta, 10);
            HVX_Vector a6 = Q6_Vh_vasl_VhR(ta, 12);
            HVX_Vector a7 = Q6_Vh_vasl_VhR(ta, 14);
            HVX_Vector b1 = Q6_Vh_vasl_VhR(tb, 2);
            HVX_Vector b2 = Q6_Vh_vasl_VhR(tb, 4);
            HVX_Vector b3 = Q6_Vh_vasl_VhR(tb, 6);
            HVX_Vector b4 = Q6_Vh_vasl_VhR(tb, 8);
            HVX_Vector b5 = Q6_Vh_vasl_VhR(tb, 10);
            HVX_Vector b6 = Q6_Vh_vasl_VhR(tb, 12);
            HVX_Vector b7 = Q6_Vh_vasl_VhR(tb, 14);
            da[7] = Q6_Vhf_vmpy_VhfVhf(Q6_Vh_vlut4_VuhPh(ta, cb64), sa);
            db[7] = Q6_Vhf_vmpy_VhfVhf(Q6_Vh_vlut4_VuhPh(tb, cb64), sb);
            da[6] = Q6_Vhf_vmpy_VhfVhf(Q6_Vh_vlut4_VuhPh(a1, cb64), sa);
            db[6] = Q6_Vhf_vmpy_VhfVhf(Q6_Vh_vlut4_VuhPh(b1, cb64), sb);
            da[5] = Q6_Vhf_vmpy_VhfVhf(Q6_Vh_vlut4_VuhPh(a2, cb64), sa);
            db[5] = Q6_Vhf_vmpy_VhfVhf(Q6_Vh_vlut4_VuhPh(b2, cb64), sb);
            da[4] = Q6_Vhf_vmpy_VhfVhf(Q6_Vh_vlut4_VuhPh(a3, cb64), sa);
            db[4] = Q6_Vhf_vmpy_VhfVhf(Q6_Vh_vlut4_VuhPh(b3, cb64), sb);
            da[3] = Q6_Vhf_vmpy_VhfVhf(Q6_Vh_vlut4_VuhPh(a4, cb64), sa);
            db[3] = Q6_Vhf_vmpy_VhfVhf(Q6_Vh_vlut4_VuhPh(b4, cb64), sb);
            da[2] = Q6_Vhf_vmpy_VhfVhf(Q6_Vh_vlut4_VuhPh(a5, cb64), sa);
            db[2] = Q6_Vhf_vmpy_VhfVhf(Q6_Vh_vlut4_VuhPh(b5, cb64), sb);
            da[1] = Q6_Vhf_vmpy_VhfVhf(Q6_Vh_vlut4_VuhPh(a6, cb64), sa);
            db[1] = Q6_Vhf_vmpy_VhfVhf(Q6_Vh_vlut4_VuhPh(b6, cb64), sb);
            da[0] = Q6_Vhf_vmpy_VhfVhf(Q6_Vh_vlut4_VuhPh(a7, cb64), sa);
            db[0] = Q6_Vhf_vmpy_VhfVhf(Q6_Vh_vlut4_VuhPh(b7, cb64), sb);
        }
    }
}

/* ------------------------------------------------------------------ */
/* fp8-E4M3-scale compressed q2s tile: 10,240 bytes = 8192 B weights
 * (same vlut4 layout) + 2048 B fp8 scales (one byte per (row, g block)).
 * Scale byte index inside tile: h*1024 + g*32 + n  (n = row within half).
 * Decode: fp8 E4M3 -> fp16 via a 256-entry uint16 LUT built once.
 */
static inline uint16_t fp8_e4m3_to_fp16_bits(uint32_t c) {
    uint32_t e = (c >> 3) & 15u;
    uint32_t m = c & 7u;
    uint32_t sign = (c & 128u) << 24;
    float f;
    if (e == 0u) {
        f = (float)m / 512.0f;
    } else {
        uint32_t bits = sign | ((e + 120u) << 23) | (m << 20);
        memcpy(&f, &bits, 4);
    }
    if (c & 128u) f = -f;
    __fp16 h = (__fp16)f;
    uint16_t out;
    memcpy(&out, &h, 2);
    return out;
}

static uint16_t g_fp8_lut[256] __attribute__((aligned(128)));
static int g_fp8_lut_ready = 0;

static void build_fp8_lut(void) {
    for (uint32_t c = 0; c < 256u; c++) g_fp8_lut[c] = fp8_e4m3_to_fp16_bits(c);
    g_fp8_lut_ready = 1;
}

/* Vector fp8-E4M3 -> fp16 decode of 64 scale bytes (unpacked to 64 uh lanes).
 *   e = (c>>3)&15, m = c&7, sign = (c&128)<<8
 *   e>0: bits = sign | ((e+8)<<10) | (m<<7)
 *   e=0: bits = sign | (6<<10) | (m<<7), and 0 when m==0
 * (all arithmetic: no table loads, so no DDR latency in the inner loop) */
static inline HVX_Vector hvx_fp8_decode_64uh(HVX_Vector x) {
    HVX_Vector v_mask15 = Q6_V_vsplat_R(0x000F000Fu);
    HVX_Vector v_mask7  = Q6_V_vsplat_R(0x00070007u);
    HVX_Vector v_mask80 = Q6_V_vsplat_R(0x00800080u);
    HVX_Vector v8       = Q6_Vh_vsplat_R(8);
    HVX_Vector v6       = Q6_Vh_vsplat_R(6);
    HVX_Vector vzero    = Q6_V_vzero();

    HVX_Vector e = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(x, 3), v_mask15);
    HVX_Vector m = Q6_V_vand_VV(x, v_mask7);
    HVX_Vector sign = Q6_Vh_vasl_VhR(Q6_V_vand_VV(x, v_mask80), 8);
    HVX_Vector m7 = Q6_Vh_vasl_VhR(m, 7);

    HVX_Vector en = Q6_Vh_vadd_VhVh(e, v8);
    HVX_Vector normal = Q6_V_vor_VV(sign, Q6_V_vor_VV(Q6_Vh_vasl_VhR(en, 10), m7));
    /* subnormal: value = m * 2^-9, exactly representable in fp16; m==0 -> 0 */
    HVX_Vector vinv512 = Q6_Vh_vsplat_R(0x1800);
    HVX_Vector mf = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_vcvt_Vuh(m), vinv512));
    HVX_Vector sub = Q6_V_vor_VV(sign, mf);
    HVX_VectorPred is_e0 = Q6_Q_vcmp_eq_VhVh(e, vzero);
    return Q6_V_vmux_QVV(is_e0, sub, normal);
}

/* Dequant a 10,240-byte fp8-scale tile to the same VTCM layout as
 * hvx_dequant_q2_tile_to_vtcm_scaled_vec.  Scales are decoded 64 at a time
 * with HVX arithmetic (hvx_fp8_decode_64uh) and duplicated per k-pair with
 * vshuff(V,V,-2); weights via vlut4 on the 128-B group vector as before. */
static __attribute__((noinline)) void hvx_dequant_q2f8_tile_to_vtcm_vec(uint8_t *vtcm_b, const uint8_t *src_t) {
    const uint64_t cb64 = (uint64_t)0x3c4fu | ((uint64_t)0x43deu << 16)
                        | ((uint64_t)0xbc4fu << 32) | ((uint64_t)0xc3deu << 48);
    for (uint32_t h = 0; h < 2u; h++) {
        HVX_Vector *dst_h = (HVX_Vector *)(vtcm_b + (size_t)h * 32768u);
        const HVX_Vector *wt = (const HVX_Vector *)(src_t + (size_t)h * 4096u);
        const HVX_Vector *scv = (const HVX_Vector *)(src_t + 8192u + (size_t)h * 1024u);
        for (uint32_t gj = 0; gj < 8u; gj++) {
            HVX_Vector sb = scv[gj];              /* 128 B = 4 groups of 32 scales */
            HVX_VectorPair up = Q6_Wuh_vunpack_Vub(sb);
            HVX_Vector s0 = hvx_fp8_decode_64uh(Q6_V_lo_W(up));  /* groups 4gj, 4gj+1 */
            HVX_Vector s1 = hvx_fp8_decode_64uh(Q6_V_hi_W(up));  /* groups 4gj+2, 4gj+3 */
            HVX_VectorPair d0 = Q6_W_vshuff_VVR(s0, s0, -2);     /* dup each halfword */
            HVX_VectorPair d1 = Q6_W_vshuff_VVR(s1, s1, -2);
            HVX_Vector scs[4];
            scs[0] = Q6_V_lo_W(d0); scs[1] = Q6_V_hi_W(d0);
            scs[2] = Q6_V_lo_W(d1); scs[3] = Q6_V_hi_W(d1);
            for (uint32_t q = 0; q < 4u; q++) {
                uint32_t g = 4u * gj + q;
                HVX_Vector t = wt[g];
                HVX_Vector vsc = scs[q];
                for (uint32_t k = 0; k < 8u; k++) {
                    HVX_Vector idx = Q6_Vh_vlut4_VuhPh(t, cb64);
                    HVX_Vector r = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(idx, vsc));
                    dst_h[8u * g + (7u - k)] = r;
                    HVX_Vector t2 = Q6_Vh_vadd_VhVh(t, t);
                    t = Q6_Vh_vadd_VhVh(t2, t2);
                }
            }
        }
    }
}

/* timer read with compiler barriers so memory work cannot be hoisted/sunk
 * across it (HAP_perf_get_qtimer_count's asm has no memory clobber). */
static inline uint64_t moe_tick(void) {
    __asm__ volatile("" ::: "memory");
    uint64_t t = HAP_perf_get_qtimer_count();
    __asm__ volatile("" ::: "memory");
    return t;
}

/* raw HVX read-bandwidth probe: sum all 128-B vectors of the blob */
static volatile uint32_t g_read_sink;
static __attribute__((noinline)) uint32_t hvx_sum_blob(const uint8_t *p, size_t bytes) {
    const HVX_Vector *v = (const HVX_Vector *)p;
    size_t n = bytes >> 7;
    HVX_Vector acc = Q6_V_vzero();
    for (size_t i = 0; i < n; i++) acc = Q6_Vw_vadd_VwVw(acc, (HVX_Vector)v[i]);
    /* reduce: store to stack and sum scalar */
    uint32_t tmp[32] __attribute__((aligned(128)));
    *(HVX_Vector *)tmp = acc;
    uint32_t s = 0;
    for (int i = 0; i < 32; i++) s += tmp[i];
    g_read_sink = s;
    return s;
}

/* HMX-only cost for one 512x64 matrix tile already dequantized in vtcm_b:
 * n_sub_k mpy 32x32 calls (one half = 16 sub-k tiles, 2 halves). */
static __attribute__((noinline)) void hmx_mpy_tile_only(const uint8_t *a_tile, const uint8_t *vtcm_b,
                              uint8_t *c_hmx, uint32_t n_sub_k) {
    hmx_mit_mpy_32x32(a_tile, vtcm_b,          c_hmx,         n_sub_k);
    hmx_mit_mpy_32x32(a_tile, vtcm_b + 32768u, c_hmx + 2048u, n_sub_k);
}

static void power_up_turbo(void) {
    HAP_power_request_t req;
    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_DCVS_v3;
    req.dcvs_v3.set_dcvs_enable = TRUE;
    req.dcvs_v3.dcvs_enable = TRUE;
    req.dcvs_v3.dcvs_option = HAP_DCVS_V2_PERFORMANCE_MODE;
    req.dcvs_v3.set_bus_params = TRUE;
    req.dcvs_v3.bus_params.min_corner = HAP_DCVS_VCORNER_DISABLE;
    req.dcvs_v3.bus_params.max_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.set_core_params = TRUE;
    req.dcvs_v3.core_params.min_corner = HAP_DCVS_VCORNER_DISABLE;
    req.dcvs_v3.core_params.max_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.set_sleep_disable = FALSE;
    req.dcvs_v3.sleep_disable = FALSE;
    req.dcvs_v3.set_latency = TRUE;
    req.dcvs_v3.latency = 100;
    HAP_power_set((void *)&g_pstate, &req);

    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_HVX;
    req.hvx.power_up = TRUE;
    HAP_power_set((void *)&g_pstate, &req);

    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_HMX;
    req.hmx.power_up = TRUE;
    HAP_power_set((void *)&g_pstate, &req);
}

int hmx_prefill_open_session(int *lock_api_used) {
    *lock_api_used = 0;
    if (g_ctx_id != 0 && g_vtcm != NULL) {
        *lock_api_used = (int)g_lkind;
        return AEE_SUCCESS;
    }

    power_up_turbo();
    g_lkind = pick_lock_api();
    *lock_api_used = (int)g_lkind;

    compute_res_attr_t res_info;
    int rc = HAP_compute_res_attr_init(&res_info);
    if (rc != AEE_SUCCESS) return rc;
    rc = HAP_compute_res_attr_set_vtcm_param(&res_info, VTCM_REQ, 1);
    if (rc != AEE_SUCCESS) return rc;
    if (g_lkind == LOCK_LEGACY) {
        rc = HAP_compute_res_attr_set_hmx_param(&res_info, 1);
        if (rc != AEE_SUCCESS) return rc;
    }

    g_ctx_id = HAP_compute_res_acquire(&res_info, 100000);
    if (g_ctx_id == 0) return AEE_ERESOURCENOTFOUND;
    g_vtcm = (uint8_t *)HAP_compute_res_attr_get_vtcm_ptr(&res_info);
    if (!g_vtcm) {
        HAP_compute_res_release(g_ctx_id);
        g_ctx_id = 0;
        return AEE_ENOMEMORY;
    }
    return AEE_SUCCESS;
}

int hmx_prefill_close_session(void) {
    if (g_ctx_id != 0) {
        HAP_compute_res_release(g_ctx_id);
        g_ctx_id = 0;
        g_vtcm = NULL;
    }
    return AEE_SUCCESS;
}

int hmx_prefill_gemm_q4(
    const unsigned short *A_fp16, int A_fp16Len,
    const unsigned char *B_q4, int B_q4Len,
    unsigned short *C_fp16, int C_fp16Len,
    int M, int K, int N
) {
    if (g_ctx_id == 0 || !g_vtcm) {
        int dummy = 0;
        int orc = hmx_prefill_open_session(&dummy);
        if (orc != AEE_SUCCESS) return orc;
    }
    if (M <= 0 || M > 128 || K <= 0 || N <= 0 || (K % (int)K_TILE) != 0 || (N & 63)) return AEE_EBADPARM;

    uint32_t n_ktiles = (uint32_t)K / K_TILE;
    uint32_t n_mtiles = ((uint32_t)M + HMX_TILE_M - 1U) / HMX_TILE_M;
    uint32_t n_ntiles = (uint32_t)N / HMX_TILE_N;
    const size_t q4_tile_bytes = 20480U;
    size_t need_q4 = (size_t)n_ntiles * (size_t)n_ktiles * q4_tile_bytes;
    if (A_fp16Len < M * K || (size_t)B_q4Len < need_q4 || C_fp16Len < M * N) return AEE_EBADPARM;

    size_t a_tile_bytes = (size_t)HMX_TILE_M * K_TILE * sizeof(__fp16); /* 32 KB */
    size_t a_all_bytes  = (size_t)n_ktiles * (size_t)n_mtiles * a_tile_bytes;
    size_t b_tile_bytes = (size_t)K_TILE * HMX_TILE_N * sizeof(__fp16); /* 64 KB */
    size_t c_tile_bytes = (size_t)HMX_TILE_M * HMX_TILE_N * sizeof(__fp16); /* 4 KB */

    size_t off_a_tmp  = (a_all_bytes + 4095U) & ~4095U;
    size_t off_b      = off_a_tmp + a_tile_bytes;
    size_t off_scales = off_b + b_tile_bytes;
    size_t off_c_hmx  = off_scales + 4096U;
    size_t off_c_tmp  = off_c_hmx + c_tile_bytes;
    size_t off_acc    = off_c_tmp + c_tile_bytes;
    size_t total_vtcm = off_acc + (size_t)n_mtiles * c_tile_bytes;
    if (total_vtcm > VTCM_REQ) return AEE_ENOMEMORY;

    unsigned int *hmx_busy = NULL;
    compute_res_hmx_mutex_t hmx_mutex;
    memset(&hmx_mutex, 0, sizeof(hmx_mutex));
    bool locked = false;
    int rc = AEE_SUCCESS;

    if (g_lkind == LOCK_4) {
        rc = HAP_compute_res_hmx_lock4(g_ctx_id, &hmx_busy, 100000);
        if (rc == AEE_SUCCESS && hmx_busy) { *hmx_busy = 1U; locked = true; }
    } else if (g_lkind == LOCK_3) {
        rc = HAP_compute_res_hmx_lock3(g_ctx_id, HAP_COMPUTE_RES_HMX_NON_SHARED, &hmx_mutex, 100000);
        if (rc == AEE_SUCCESS && hmx_mutex.lock) { hmx_mutex.lock(hmx_mutex.mutex); locked = true; }
    } else {
        rc = HAP_compute_res_hmx_lock(g_ctx_id);
        if (rc == AEE_SUCCESS) locked = true;
    }
    if (!locked) return rc != AEE_SUCCESS ? rc : AEE_EFAILED;

    uint8_t *vtcm_a_all  = g_vtcm;
    uint8_t *vtcm_a_tmp  = g_vtcm + off_a_tmp;
    uint8_t *vtcm_b      = g_vtcm + off_b;
    uint8_t *vtcm_scales = g_vtcm + off_scales;
    uint8_t *vtcm_c_hmx  = g_vtcm + off_c_hmx;
    uint8_t *vtcm_c_tmp  = g_vtcm + off_c_tmp;
    uint8_t *vtcm_acc    = g_vtcm + off_acc;

    hmx_mit_init_unit_scales(vtcm_scales);
    hmx_mit_set_bias(vtcm_scales);

    const uint8_t *b_base = (const uint8_t *)B_q4;
    __fp16 *c_out = (__fp16 *)C_fp16;

    /* 1. Pack A[M x K] into VTCM HMX activation tiles (zero-padding rows >= M) */
    for (uint32_t kti = 0; kti < n_ktiles; kti++) {
        for (uint32_t mi = 0; mi < n_mtiles; mi++) {
            uint8_t *dst_a = vtcm_a_all + ((size_t)kti * n_mtiles + mi) * a_tile_bytes;
            for (uint32_t r = 0; r < HMX_TILE_M; r++) {
                uint32_t row = mi * HMX_TILE_M + r;
                uint8_t *dst_row = vtcm_a_tmp + (size_t)r * K_TILE * sizeof(__fp16);
                if (row < (uint32_t)M) {
                    const uint8_t *row_src = (const uint8_t *)((const __fp16 *)A_fp16
                        + (size_t)row * (size_t)K + (size_t)kti * K_TILE);
                    hvx_copy_128(dst_row, row_src, K_TILE * sizeof(__fp16));
                } else {
                    memset(dst_row, 0, K_TILE * sizeof(__fp16));
                }
            }
            hmx_mit_interleave_act_32xK(dst_a, (const __fp16 *)vtcm_a_tmp, K_TILE);
        }
    }

    /* 2. Stream Q4 B tiles -> HVX dequant into VTCM -> MIT HMX GEMM -> HVX accumulate */
    const uint32_t n_sub_k = K_TILE / HMX_FP16_TILE_N_COLS; /* 16 */
    size_t total_btiles = (size_t)n_ntiles * (size_t)n_ktiles;
    for (uint32_t ni = 0; ni < n_ntiles; ni++) {
        for (uint32_t kti = 0; kti < n_ktiles; kti++) {
            size_t bt_idx = (size_t)ni * n_ktiles + kti;
            if (bt_idx + 1 < total_btiles) {
                const uint8_t *next_b = b_base + (bt_idx + 1) * q4_tile_bytes;
                Q6_l2fetch_AP((void *)next_b, ((2560ULL << 32) | (2560ULL << 16) | 8ULL) & 0xFFFFFFFFFFFFULL);
            }
            hvx_dequant_q4_tile_to_vtcm(vtcm_b, b_base + bt_idx * q4_tile_bytes);

            for (uint32_t mi = 0; mi < n_mtiles; mi++) {
                uint8_t *a_tile = vtcm_a_all + ((size_t)kti * n_mtiles + mi) * a_tile_bytes;
                uint8_t *acc_tile = vtcm_acc + (size_t)mi * c_tile_bytes;
                uint8_t *deint_dst = (kti == 0) ? acc_tile : vtcm_c_tmp;

                /* Two 32x32 HMX matmuls covering columns 0..31 and 32..63 */
                hmx_mit_mpy_32x32(a_tile, vtcm_b,          vtcm_c_hmx,          n_sub_k);
                hmx_mit_mpy_32x32(a_tile, vtcm_b + 32768U, vtcm_c_hmx + 2048U,  n_sub_k);
                hmx_mit_deinterleave_32x64(deint_dst, vtcm_c_hmx, vtcm_c_hmx + 2048U);

                if (kti > 0) {
                    hvx_add_fp16_32x64(acc_tile, vtcm_c_tmp);
                }
            }
        }
        for (uint32_t mi = 0; mi < n_mtiles; mi++) {
            uint32_t row0 = mi * HMX_TILE_M;
            uint32_t nrows = (uint32_t)M - row0;
            if (nrows > HMX_TILE_M) nrows = HMX_TILE_M;
            hvx_store_rows_strided(
                c_out + (size_t)row0 * (size_t)N + (size_t)ni * HMX_TILE_N,
                vtcm_acc + (size_t)mi * c_tile_bytes,
                (uint32_t)N, nrows
            );
        }
    }

    if (locked) {
        if (g_lkind == LOCK_4) {
            if (hmx_busy) *hmx_busy = 0U;
            HAP_compute_res_hmx_unlock4(g_ctx_id, hmx_busy);
        } else if (g_lkind == LOCK_3) {
            if (hmx_mutex.unlock) hmx_mutex.unlock(hmx_mutex.mutex);
            HAP_compute_res_hmx_unlock3(g_ctx_id, HAP_COMPUTE_RES_HMX_NON_SHARED, &hmx_mutex);
        } else {
            HAP_compute_res_hmx_unlock(g_ctx_id);
        }
    }
    return rc;
}

int hmx_prefill_gemm_q2(
    const unsigned short *A_fp16, int A_fp16Len,
    const unsigned char *B_q2, int B_q2Len,
    unsigned short *C_fp16, int C_fp16Len,
    int M, int K, int N
) {
    if (g_ctx_id == 0 || !g_vtcm) {
        int dummy = 0;
        int orc = hmx_prefill_open_session(&dummy);
        if (orc != AEE_SUCCESS) return orc;
    }
    if (M <= 0 || M > 128 || K <= 0 || N <= 0 || (K % (int)K_TILE) != 0 || (N & 63)) return AEE_EBADPARM;

    uint32_t n_ktiles = (uint32_t)K / K_TILE;
    uint32_t n_mtiles = ((uint32_t)M + HMX_TILE_M - 1U) / HMX_TILE_M;
    uint32_t n_ntiles = (uint32_t)N / HMX_TILE_N;
    const size_t q2_tile_bytes = 8192U;
    size_t need_q2 = (size_t)n_ntiles * (size_t)n_ktiles * q2_tile_bytes;
    if (A_fp16Len < M * K || (size_t)B_q2Len < need_q2 || C_fp16Len < M * N) return AEE_EBADPARM;

    size_t a_tile_bytes = (size_t)HMX_TILE_M * K_TILE * sizeof(__fp16); /* 32 KB */
    size_t a_all_bytes  = (size_t)n_ktiles * (size_t)n_mtiles * a_tile_bytes;
    size_t b_tile_bytes = (size_t)K_TILE * HMX_TILE_N * sizeof(__fp16); /* 64 KB */
    size_t c_tile_bytes = (size_t)HMX_TILE_M * HMX_TILE_N * sizeof(__fp16); /* 4 KB */

    size_t off_a_tmp  = (a_all_bytes + 4095U) & ~4095U;
    size_t off_b      = off_a_tmp + a_tile_bytes;
    size_t off_scales = off_b + b_tile_bytes;
    size_t off_c_hmx  = off_scales + 4096U;
    size_t off_c_tmp  = off_c_hmx + c_tile_bytes;
    size_t off_acc    = off_c_tmp + c_tile_bytes;
    size_t total_vtcm = off_acc + (size_t)n_mtiles * c_tile_bytes;
    if (total_vtcm > VTCM_REQ) return AEE_ENOMEMORY;

    unsigned int *hmx_busy = NULL;
    compute_res_hmx_mutex_t hmx_mutex;
    memset(&hmx_mutex, 0, sizeof(hmx_mutex));
    bool locked = false;
    int rc = AEE_SUCCESS;

    if (g_lkind == LOCK_4) {
        rc = HAP_compute_res_hmx_lock4(g_ctx_id, &hmx_busy, 100000);
        if (rc == AEE_SUCCESS && hmx_busy) { *hmx_busy = 1U; locked = true; }
    } else if (g_lkind == LOCK_3) {
        rc = HAP_compute_res_hmx_lock3(g_ctx_id, HAP_COMPUTE_RES_HMX_NON_SHARED, &hmx_mutex, 100000);
        if (rc == AEE_SUCCESS && hmx_mutex.lock) { hmx_mutex.lock(hmx_mutex.mutex); locked = true; }
    } else {
        rc = HAP_compute_res_hmx_lock(g_ctx_id);
        if (rc == AEE_SUCCESS) locked = true;
    }
    if (!locked) return rc != AEE_SUCCESS ? rc : AEE_EFAILED;

    uint8_t *vtcm_a_all  = g_vtcm;
    uint8_t *vtcm_a_tmp  = g_vtcm + off_a_tmp;
    uint8_t *vtcm_b      = g_vtcm + off_b;
    uint8_t *vtcm_scales = g_vtcm + off_scales;
    uint8_t *vtcm_c_hmx  = g_vtcm + off_c_hmx;
    uint8_t *vtcm_c_tmp  = g_vtcm + off_c_tmp;
    uint8_t *vtcm_acc    = g_vtcm + off_acc;

    hmx_mit_init_unit_scales(vtcm_scales);
    hmx_mit_set_bias(vtcm_scales);

    const uint8_t *b_base = (const uint8_t *)B_q2;
    __fp16 *c_out = (__fp16 *)C_fp16;

    /* 1. Pack A[M x K] into VTCM HMX activation tiles (zero-padding rows >= M) */
    for (uint32_t kti = 0; kti < n_ktiles; kti++) {
        for (uint32_t mi = 0; mi < n_mtiles; mi++) {
            uint8_t *dst_a = vtcm_a_all + ((size_t)kti * n_mtiles + mi) * a_tile_bytes;
            for (uint32_t r = 0; r < HMX_TILE_M; r++) {
                uint32_t row = mi * HMX_TILE_M + r;
                uint8_t *dst_row = vtcm_a_tmp + (size_t)r * K_TILE * sizeof(__fp16);
                if (row < (uint32_t)M) {
                    const uint8_t *row_src = (const uint8_t *)((const __fp16 *)A_fp16
                        + (size_t)row * (size_t)K + (size_t)kti * K_TILE);
                    hvx_copy_128(dst_row, row_src, K_TILE * sizeof(__fp16));
                } else {
                    memset(dst_row, 0, K_TILE * sizeof(__fp16));
                }
            }
            hmx_mit_interleave_act_32xK(dst_a, (const __fp16 *)vtcm_a_tmp, K_TILE);
        }
    }

    /* 2. Stream Q2 B tiles -> HVX dequant into VTCM -> MIT HMX GEMM -> HVX accumulate */
    const uint32_t n_sub_k = K_TILE / HMX_FP16_TILE_N_COLS; /* 16 */
    size_t total_btiles = (size_t)n_ntiles * (size_t)n_ktiles;
    for (uint32_t ni = 0; ni < n_ntiles; ni++) {
        for (uint32_t kti = 0; kti < n_ktiles; kti++) {
            size_t bt_idx = (size_t)ni * n_ktiles + kti;
            if (bt_idx + 1 < total_btiles) {
                const uint8_t *next_b = b_base + (bt_idx + 1) * q2_tile_bytes;
                Q6_l2fetch_AP((void *)next_b, ((2560ULL << 32) | (2560ULL << 16) | 8ULL) & 0xFFFFFFFFFFFFULL);
            }
            hvx_dequant_q2_tile_to_vtcm(vtcm_b, b_base + bt_idx * q2_tile_bytes);

            for (uint32_t mi = 0; mi < n_mtiles; mi++) {
                uint8_t *a_tile = vtcm_a_all + ((size_t)kti * n_mtiles + mi) * a_tile_bytes;
                uint8_t *acc_tile = vtcm_acc + (size_t)mi * c_tile_bytes;
                uint8_t *deint_dst = (kti == 0) ? acc_tile : vtcm_c_tmp;

                /* Two 32x32 HMX matmuls covering columns 0..31 and 32..63 */
                hmx_mit_mpy_32x32(a_tile, vtcm_b,          vtcm_c_hmx,          n_sub_k);
                hmx_mit_mpy_32x32(a_tile, vtcm_b + 32768U, vtcm_c_hmx + 2048U,  n_sub_k);
                hmx_mit_deinterleave_32x64(deint_dst, vtcm_c_hmx, vtcm_c_hmx + 2048U);

                if (kti > 0) {
                    hvx_add_fp16_32x64(acc_tile, vtcm_c_tmp);
                }
            }
        }
        for (uint32_t mi = 0; mi < n_mtiles; mi++) {
            uint32_t row0 = mi * HMX_TILE_M;
            uint32_t nrows = (uint32_t)M - row0;
            if (nrows > HMX_TILE_M) nrows = HMX_TILE_M;
            hvx_store_rows_strided(
                c_out + (size_t)row0 * (size_t)N + (size_t)ni * HMX_TILE_N,
                vtcm_acc + (size_t)mi * c_tile_bytes,
                (uint32_t)N, nrows
            );
        }
    }

    if (locked) {
        if (g_lkind == LOCK_4) {
            if (hmx_busy) *hmx_busy = 0U;
            HAP_compute_res_hmx_unlock4(g_ctx_id, hmx_busy);
        } else if (g_lkind == LOCK_3) {
            if (hmx_mutex.unlock) hmx_mutex.unlock(hmx_mutex.mutex);
            HAP_compute_res_hmx_unlock3(g_ctx_id, HAP_COMPUTE_RES_HMX_NON_SHARED, &hmx_mutex);
        } else {
            HAP_compute_res_hmx_unlock(g_ctx_id);
        }
    }
    return rc;
}

int hmx_prefill_gemm_q2s(
    const unsigned short *A_fp16, int A_fp16Len,
    const unsigned char *B_q2s, int B_q2sLen,
    unsigned short *C_fp16, int C_fp16Len,
    int M, int K, int N, float gs
) {
    if (g_ctx_id == 0 || !g_vtcm) {
        int dummy = 0;
        int orc = hmx_prefill_open_session(&dummy);
        if (orc != AEE_SUCCESS) return orc;
    }
    if (M <= 0 || M > 128 || K <= 0 || N <= 0 || (K % (int)K_TILE) != 0 || (N & 63)) return AEE_EBADPARM;

    uint32_t n_ktiles = (uint32_t)K / K_TILE;
    uint32_t n_mtiles = ((uint32_t)M + HMX_TILE_M - 1U) / HMX_TILE_M;
    uint32_t n_ntiles = (uint32_t)N / HMX_TILE_N;
    const size_t q2_tile_bytes = 16384U;
    size_t need_q2 = (size_t)n_ntiles * (size_t)n_ktiles * q2_tile_bytes;
    if (A_fp16Len < M * K || (size_t)B_q2sLen < need_q2 || C_fp16Len < M * N) return AEE_EBADPARM;

    size_t a_tile_bytes = (size_t)HMX_TILE_M * K_TILE * sizeof(__fp16); /* 32 KB */
    size_t a_all_bytes  = (size_t)n_ktiles * (size_t)n_mtiles * a_tile_bytes;
    size_t b_tile_bytes = (size_t)K_TILE * HMX_TILE_N * sizeof(__fp16); /* 64 KB */
    size_t c_tile_bytes = (size_t)HMX_TILE_M * HMX_TILE_N * sizeof(__fp16); /* 4 KB */

    size_t off_a_tmp  = (a_all_bytes + 4095U) & ~4095U;
    size_t off_b      = off_a_tmp + a_tile_bytes;
    size_t off_scales = off_b + b_tile_bytes;
    size_t off_c_hmx  = off_scales + 4096U;
    size_t off_c_tmp  = off_c_hmx + c_tile_bytes;
    size_t off_acc    = off_c_tmp + c_tile_bytes;
    size_t total_vtcm = off_acc + (size_t)n_mtiles * c_tile_bytes;
    if (total_vtcm > VTCM_REQ) return AEE_ENOMEMORY;

    unsigned int *hmx_busy = NULL;
    compute_res_hmx_mutex_t hmx_mutex;
    memset(&hmx_mutex, 0, sizeof(hmx_mutex));
    bool locked = false;
    int rc = AEE_SUCCESS;

    if (g_lkind == LOCK_4) {
        rc = HAP_compute_res_hmx_lock4(g_ctx_id, &hmx_busy, 100000);
        if (rc == AEE_SUCCESS && hmx_busy) { *hmx_busy = 1U; locked = true; }
    } else if (g_lkind == LOCK_3) {
        rc = HAP_compute_res_hmx_lock3(g_ctx_id, HAP_COMPUTE_RES_HMX_NON_SHARED, &hmx_mutex, 100000);
        if (rc == AEE_SUCCESS && hmx_mutex.lock) { hmx_mutex.lock(hmx_mutex.mutex); locked = true; }
    } else {
        rc = HAP_compute_res_hmx_lock(g_ctx_id);
        if (rc == AEE_SUCCESS) locked = true;
    }
    if (!locked) return rc != AEE_SUCCESS ? rc : AEE_EFAILED;

    uint8_t *vtcm_a_all  = g_vtcm;
    uint8_t *vtcm_a_tmp  = g_vtcm + off_a_tmp;
    uint8_t *vtcm_b      = g_vtcm + off_b;
    uint8_t *vtcm_scales = g_vtcm + off_scales;
    uint8_t *vtcm_c_hmx  = g_vtcm + off_c_hmx;
    uint8_t *vtcm_c_tmp  = g_vtcm + off_c_tmp;
    uint8_t *vtcm_acc    = g_vtcm + off_acc;

    hmx_mit_init_unit_scales(vtcm_scales);
    hmx_mit_set_bias(vtcm_scales);

    const uint8_t *b_base = (const uint8_t *)B_q2s;
    __fp16 *c_out = (__fp16 *)C_fp16;

    /* 1. Pack A[M x K] into VTCM HMX activation tiles (zero-padding rows >= M) */
    for (uint32_t kti = 0; kti < n_ktiles; kti++) {
        for (uint32_t mi = 0; mi < n_mtiles; mi++) {
            uint8_t *dst_a = vtcm_a_all + ((size_t)kti * n_mtiles + mi) * a_tile_bytes;
            for (uint32_t r = 0; r < HMX_TILE_M; r++) {
                uint32_t row = mi * HMX_TILE_M + r;
                uint8_t *dst_row = vtcm_a_tmp + (size_t)r * K_TILE * sizeof(__fp16);
                if (row < (uint32_t)M) {
                    const uint8_t *row_src = (const uint8_t *)((const __fp16 *)A_fp16
                        + (size_t)row * (size_t)K + (size_t)kti * K_TILE);
                    hvx_copy_128(dst_row, row_src, K_TILE * sizeof(__fp16));
                } else {
                    memset(dst_row, 0, K_TILE * sizeof(__fp16));
                }
            }
            hmx_mit_interleave_act_32xK(dst_a, (const __fp16 *)vtcm_a_tmp, K_TILE);
        }
    }

    /* 2. Stream Q2 B tiles -> HVX dequant into VTCM -> MIT HMX GEMM -> HVX accumulate */
    const uint32_t n_sub_k = K_TILE / HMX_FP16_TILE_N_COLS; /* 16 */
    size_t total_btiles = (size_t)n_ntiles * (size_t)n_ktiles;
    for (uint32_t ni = 0; ni < n_ntiles; ni++) {
        for (uint32_t kti = 0; kti < n_ktiles; kti++) {
            size_t bt_idx = (size_t)ni * n_ktiles + kti;
            if (bt_idx + 1 < total_btiles) {
                const uint8_t *next_b = b_base + (bt_idx + 1) * q2_tile_bytes;
                Q6_l2fetch_AP((void *)next_b, ((2560ULL << 32) | (2560ULL << 16) | 8ULL) & 0xFFFFFFFFFFFFULL);
            }
            hvx_dequant_q2_tile_to_vtcm_scaled_vec(vtcm_b, b_base + bt_idx * q2_tile_bytes);

            for (uint32_t mi = 0; mi < n_mtiles; mi++) {
                uint8_t *a_tile = vtcm_a_all + ((size_t)kti * n_mtiles + mi) * a_tile_bytes;
                uint8_t *acc_tile = vtcm_acc + (size_t)mi * c_tile_bytes;
                uint8_t *deint_dst = (kti == 0) ? acc_tile : vtcm_c_tmp;

                /* Two 32x32 HMX matmuls covering columns 0..31 and 32..63 */
                hmx_mit_mpy_32x32(a_tile, vtcm_b,          vtcm_c_hmx,          n_sub_k);
                hmx_mit_mpy_32x32(a_tile, vtcm_b + 32768U, vtcm_c_hmx + 2048U,  n_sub_k);
                hmx_mit_deinterleave_32x64(deint_dst, vtcm_c_hmx, vtcm_c_hmx + 2048U);

                if (kti > 0) {
                    hvx_add_fp16_32x64(acc_tile, vtcm_c_tmp);
                }
            }
        }
        for (uint32_t mi = 0; mi < n_mtiles; mi++) {
            uint32_t row0 = mi * HMX_TILE_M;
            uint32_t nrows = (uint32_t)M - row0;
            if (nrows > HMX_TILE_M) nrows = HMX_TILE_M;
            __fp16 gsh = (__fp16)gs;
            uint16_t gsb;
            memcpy(&gsb, &gsh, 2);
            hvx_store_rows_strided_scaled(
                c_out + (size_t)row0 * (size_t)N + (size_t)ni * HMX_TILE_N,
                vtcm_acc + (size_t)mi * c_tile_bytes,
                (uint32_t)N, nrows, gsb
            );
        }
    }

    if (locked) {
        if (g_lkind == LOCK_4) {
            if (hmx_busy) *hmx_busy = 0U;
            HAP_compute_res_hmx_unlock4(g_ctx_id, hmx_busy);
        } else if (g_lkind == LOCK_3) {
            if (hmx_mutex.unlock) hmx_mutex.unlock(hmx_mutex.mutex);
            HAP_compute_res_hmx_unlock3(g_ctx_id, HAP_COMPUTE_RES_HMX_NON_SHARED, &hmx_mutex);
        } else {
            HAP_compute_res_hmx_unlock(g_ctx_id);
        }
    }
    return rc;
}


/* ------------------------------------------------------------------ */
/* Fused Qwen4 MoE layer, M=1: 8 experts, gate/up/silu/down + weighted
 * sum, all in one FastRPC call (one HMX lock, one VTCM layout).
 *
 * B_q2s layout: 8 expert records back to back; each record is
 *   gate [mi x K]  (q2s tiles, 16384 B per 512x64 tile)
 *   up   [mi x K]
 *   down [K x mi]
 * gs = 24 floats: [3*e+0]=gate, [3*e+1]=up, [3*e+2]=down global scale.
 * weights = 8 router weights. OUT = sum_e w_e * y_e (fp16, K values).
 */

/* exp(x) via 2^(x*log2e) and a 4-term 2^f polynomial; no libm on the CDSP. */
static float moe_exp(float x) {
    if (x < -30.0f) return 0.0f;
    if (x > 30.0f) x = 30.0f;
    float y = x * 1.4426950408889634f;
    int n = (int)(y >= 0.0f ? (y + 0.5f) : (y - 0.5f));
    float f = y - (float)n;
    float p = 1.0f + f * (0.69314718f + f * (0.24022651f + f * (0.05550411f + f * 0.00961813f)));
    uint32_t bits;
    memcpy(&bits, &p, 4);
    bits += (uint32_t)n << 23;
    float r;
    memcpy(&r, &bits, 4);
    return r;
}

/* act[i] = fp16(silu(g[i]) * u[i]) in fp32 */
static void moe_silu_mul_fp16(__fp16 *dst, const __fp16 *g, const __fp16 *u, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        float gf = (float)g[i];
        float uf = (float)u[i];
        float s = gf / (1.0f + moe_exp(-gf));
        dst[i] = (__fp16)(s * uf);
    }
}

/* ---- HVX epilogue (sf = fp32, 32 lanes) --------------------------------
 * silu(g)*u with g,u fp16 from HMX: convert 64 halves -> two 32-lane fp32
 * vectors (Q6_Wsf_vcvt_Vhf), compute silu with a 2^f polynomial for exp
 * (same coefficients as moe_exp) and a reciprocal via integer bit hack +
 * 2 Newton steps (max rel err 6.7e-6), multiply, convert back to fp16. */
static inline HVX_Vector moe_silu32(HVX_Vector g) {
    HVX_Vector ng = Q6_Vsf_vfneg_Vsf(g);
    ng = Q6_Vsf_vmax_VsfVsf(ng, Q6_V_vsplat_R(0xc1f00000u)); /* clamp -g to [-30,30] */
    ng = Q6_Vsf_vmin_VsfVsf(ng, Q6_V_vsplat_R(0x41f00000u));
    HVX_Vector y = Q6_Vsf_vmpy_VsfVsf(ng, Q6_V_vsplat_R(0x3fb8aa3bu)); /* * log2e */
    HVX_Vector magic = Q6_V_vsplat_R(0x4b400000u);   /* 1.5*2^23: round-to-int trick */
    HVX_Vector tmp = Q6_Vsf_vadd_VsfVsf(y, magic);
    HVX_Vector kf = Q6_Vsf_vsub_VsfVsf(tmp, magic);
    HVX_Vector f = Q6_Vsf_vsub_VsfVsf(y, kf);
    HVX_Vector p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(f, Q6_V_vsplat_R(0x3c1d955cu)), Q6_V_vsplat_R(0x3d635847u));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(f, p), Q6_V_vsplat_R(0x3e75fdf0u));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(f, p), Q6_V_vsplat_R(0x3f317218u));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(f, p), Q6_V_vsplat_R(0x3f800000u));
    /* integer reinterpret of the float lanes: sf and w share the register file */
    HVX_Vector k = Q6_Vw_vsub_VwVw(tmp, magic);
    HVX_Vector pb = Q6_Vw_vadd_VwVw(p, Q6_Vw_vasl_VwR(k, 23));
    HVX_Vector d = Q6_Vsf_vadd_VsfVsf(pb, Q6_V_vsplat_R(0x3f800000u)); /* 1+exp(-g) */
    HVX_Vector r = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7ef311c3u), d);
    HVX_Vector two = Q6_V_vsplat_R(0x40000000u);
    r = Q6_Vsf_vmpy_VsfVsf(r, Q6_Vsf_vsub_VsfVsf(two, Q6_Vsf_vmpy_VsfVsf(d, r)));
    r = Q6_Vsf_vmpy_VsfVsf(r, Q6_Vsf_vsub_VsfVsf(two, Q6_Vsf_vmpy_VsfVsf(d, r)));
    return Q6_Vsf_vmpy_VsfVsf(g, r);
}

/* dst[i] = fp16(silu(g[i])*u[i]) for n fp16 values in VTCM (n % 64 == 0).
 * Two 64-value chunks are interleaved so the silu dependency chain (poly +
 * 2 Newton reciprocal steps) of one chunk overlaps the other's: the
 * batched MoE layer spends ~0.67 ms here at M=128 with a single chain. */
/* fp16 conversion with saturation to +-65504: bf16 activations in the GPU path
 * can exceed the fp16 range, and inf/nan would poison every later layer. */
static inline HVX_Vector moe_cvt2_sat_h(HVX_Vector lo, HVX_Vector hi) {
    const HVX_Vector vmax = Q6_V_vsplat_R(0x477fe000u);  /* 65504.0f */
    const HVX_Vector vmin = Q6_V_vsplat_R(0xc77fe000u);  /* -65504.0f */
    lo = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(lo, vmin), vmax);
    hi = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(hi, vmin), vmax);
    return Q6_Vhf_vcvt_VsfVsf(lo, hi);
}

static inline void moe_silu_mul_vtcm(__fp16 *dst, const __fp16 *g, const __fp16 *u, uint32_t n) {
    uint32_t i = 0;
    for (; i + 128u <= n; i += 128u) {
        HVX_VectorPair gp0 = Q6_Wsf_vcvt_Vhf(*(const HVX_Vector *)(g + i));
        HVX_VectorPair up0 = Q6_Wsf_vcvt_Vhf(*(const HVX_Vector *)(u + i));
        HVX_VectorPair gp1 = Q6_Wsf_vcvt_Vhf(*(const HVX_Vector *)(g + i + 64u));
        HVX_VectorPair up1 = Q6_Wsf_vcvt_Vhf(*(const HVX_Vector *)(u + i + 64u));
        HVX_Vector lo0 = moe_silu32(Q6_V_lo_W(gp0));
        HVX_Vector hi0 = moe_silu32(Q6_V_hi_W(gp0));
        HVX_Vector lo1 = moe_silu32(Q6_V_lo_W(gp1));
        HVX_Vector hi1 = moe_silu32(Q6_V_hi_W(gp1));
        *(HVX_Vector *)(dst + i) = moe_cvt2_sat_h(
            Q6_Vsf_vmpy_VsfVsf(lo0, Q6_V_lo_W(up0)), Q6_Vsf_vmpy_VsfVsf(hi0, Q6_V_hi_W(up0)));
        *(HVX_Vector *)(dst + i + 64u) = moe_cvt2_sat_h(
            Q6_Vsf_vmpy_VsfVsf(lo1, Q6_V_lo_W(up1)), Q6_Vsf_vmpy_VsfVsf(hi1, Q6_V_hi_W(up1)));
    }
    for (; i < n; i += 64u) {
        HVX_VectorPair gp = Q6_Wsf_vcvt_Vhf(*(const HVX_Vector *)(g + i));
        HVX_VectorPair up = Q6_Wsf_vcvt_Vhf(*(const HVX_Vector *)(u + i));
        HVX_Vector lo = Q6_Vsf_vmpy_VsfVsf(moe_silu32(Q6_V_lo_W(gp)), Q6_V_lo_W(up));
        HVX_Vector hi = Q6_Vsf_vmpy_VsfVsf(moe_silu32(Q6_V_hi_W(gp)), Q6_V_hi_W(up));
        *(HVX_Vector *)(dst + i) = moe_cvt2_sat_h(lo, hi);
    }
}

/* acc[i] += w * y[i] for n fp16 values in VTCM (n % 64 == 0). */
static inline void moe_wsum_vtcm(float *acc, const __fp16 *y, float w, uint32_t n) {
    uint32_t wb;
    memcpy(&wb, &w, 4);
    HVX_Vector vw = Q6_V_vsplat_R(wb);
    for (uint32_t i = 0; i < n; i += 64u) {
        HVX_VectorPair yp = Q6_Wsf_vcvt_Vhf(*(const HVX_Vector *)(y + i));
        HVX_Vector *a = (HVX_Vector *)(acc + i);
        a[0] = Q6_Vsf_vadd_VsfVsf(a[0], Q6_Vsf_vmpy_VsfVsf(vw, Q6_V_lo_W(yp)));
        a[1] = Q6_Vsf_vadd_VsfVsf(a[1], Q6_Vsf_vmpy_VsfVsf(vw, Q6_V_hi_W(yp)));
    }
}

/* VTCM is HVX-access only: copy 128-byte vectors to/from a scalar buffer. */
static inline void hvx_load_bytes(void *dst, const void *vtcm_src, size_t nbytes) {
    HVX_Vector *d = (HVX_Vector *)dst;
    const HVX_Vector *s = (const HVX_Vector *)vtcm_src;
    for (size_t i = 0; i < (nbytes >> 7); i++) d[i] = s[i];
}
static inline void hvx_store_bytes(void *vtcm_dst, const void *src, size_t nbytes) {
    HVX_Vector *d = (HVX_Vector *)vtcm_dst;
    const HVX_Vector *s = (const HVX_Vector *)src;
    for (size_t i = 0; i < (nbytes >> 7); i++) d[i] = s[i];
}

/* Pack one M=1 activation row (K fp16) into n_ktiles 32x512 HMX tiles. */
static void moe_pack_act_m1(uint8_t *dst_tiles, uint8_t *a_tmp, const __fp16 *a, uint32_t K) {
    uint32_t n_ktiles = K / K_TILE;
    for (uint32_t kti = 0; kti < n_ktiles; kti++) {
        uint8_t *dst_a = dst_tiles + (size_t)kti * 32768u;
        for (uint32_t r = 0; r < HMX_TILE_M; r++) {
            uint8_t *dst_row = a_tmp + (size_t)r * K_TILE * sizeof(__fp16);
            if (r == 0) hvx_copy_128(dst_row, (const uint8_t *)(a + (size_t)kti * K_TILE), K_TILE * sizeof(__fp16));
            else memset(dst_row, 0, K_TILE * sizeof(__fp16));
        }
        hmx_mit_interleave_act_32xK(dst_a, (const __fp16 *)a_tmp, K_TILE);
    }
}

/* M=1 GEMM: C[1 x N] = gs * (A_tiles @ dequant_q2s(B)) using HMX.
 * tile_bytes = 16384 (fp16 scales) or 10240 (fp8 scales, compressed=1). */
static void moe_gemm_m1(
    const uint8_t *a_tiles, const uint8_t *b, uint32_t n_ntiles, uint32_t n_ktiles,
    uint8_t *vtcm_b, uint8_t *vtcm_c_hmx, uint8_t *vtcm_c_tmp, uint8_t *vtcm_acc,
    __fp16 *c_out, uint32_t N, float gs, uint32_t tile_bytes, int compressed, int deq2
) {
    const uint32_t n_sub_k = K_TILE / HMX_FP16_TILE_N_COLS; /* 16 */
    __fp16 gsh = (__fp16)gs;
    uint16_t gsb;
    memcpy(&gsb, &gsh, 2);
    size_t total_btiles = (size_t)n_ntiles * (size_t)n_ktiles;
    for (uint32_t ni = 0; ni < n_ntiles; ni++) {
        for (uint32_t kti = 0; kti < n_ktiles; kti++) {
            size_t bt_idx = (size_t)ni * n_ktiles + kti;
            if (bt_idx + 1 < total_btiles) {
                const uint8_t *next_b = b + (bt_idx + 1) * tile_bytes;
                Q6_l2fetch_AP((void *)next_b, ((2560ULL << 32) | (2560ULL << 16) | 8ULL) & 0xFFFFFFFFFFFFULL);
            }
            if (compressed)
                hvx_dequant_q2f8_tile_to_vtcm_vec(vtcm_b, b + bt_idx * tile_bytes);
            else if (deq2 == 0)
                hvx_dequant_q2_tile_to_vtcm_scaled_vec(vtcm_b, b + bt_idx * tile_bytes);
            else
                hvx_dequant_q2_tile_to_vtcm_scaled_vec2(vtcm_b, b + bt_idx * tile_bytes);
            uint8_t *a_tile = (uint8_t *)(a_tiles + (size_t)kti * 32768u);
            uint8_t *deint_dst = (kti == 0) ? vtcm_acc : vtcm_c_tmp;
            hmx_mit_mpy_32x32(a_tile, vtcm_b,         vtcm_c_hmx,         n_sub_k);
            hmx_mit_mpy_32x32(a_tile, vtcm_b + 32768u, vtcm_c_hmx + 2048u, n_sub_k);
            hmx_mit_deinterleave_32x64(deint_dst, vtcm_c_hmx, vtcm_c_hmx + 2048u);
            if (kti > 0) hvx_add_fp16_32x64(vtcm_acc, vtcm_c_tmp);
        }
        hvx_store_rows_strided_scaled(c_out + (size_t)ni * HMX_TILE_N, vtcm_acc, N, 1, gsb);
    }
}

int hmx_prefill_moe_layer_x(
    const unsigned short *A_fp16, int A_fp16Len,
    const unsigned char *B_q2s, int B_q2sLen,
    const float *gs, int gsLen,
    const float *weights, int weightsLen,
    int K, int mi, int mode, int do_prof,
    float *PROF, int PROFLen,
    unsigned short *OUT_fp16, int OUT_fp16Len);

int hmx_prefill_moe_layer_q2s(
    const unsigned short *A_fp16, int A_fp16Len,
    const unsigned char *B_q2s, int B_q2sLen,
    const float *gs, int gsLen,
    const float *weights, int weightsLen,
    int K, int mi,
    unsigned short *OUT_fp16, int OUT_fp16Len
) {
    return hmx_prefill_moe_layer_x(A_fp16, A_fp16Len, B_q2s, B_q2sLen, gs, gsLen,
                                   weights, weightsLen, K, mi, 0, 0, NULL, 0,
                                   OUT_fp16, OUT_fp16Len);
}

/* mode 0 = fp16-scale tiles (16384 B), mode 1 = fp8-scale tiles (10240 B).
 * PROF (if do_prof and PROFLen >= 8): [0]=raw_read_ms, [1]=dequant_ms,
 * [2]=hmx_ms, [3]=one_matrix_ms, [4]=raw_read_fp8_ms, [5]=dequant_fp8_ms. */
int hmx_prefill_moe_layer_x(
    const unsigned short *A_fp16, int A_fp16Len,
    const unsigned char *B_q2s, int B_q2sLen,
    const float *gs, int gsLen,
    const float *weights, int weightsLen,
    int K, int mi, int mode, int do_prof,
    float *PROF, int PROFLen,
    unsigned short *OUT_fp16, int OUT_fp16Len
) {
    float *prof = do_prof ? PROF : NULL;
    int profLen = do_prof ? PROFLen : 0;
    if (g_ctx_id == 0 || !g_vtcm) {
        int dummy = 0;
        int orc = hmx_prefill_open_session(&dummy);
        if (orc != AEE_SUCCESS) return orc;
    }
    if (K <= 0 || mi <= 0 || (K % (int)K_TILE) != 0 || (mi % 64) != 0 || (K & 63)) return AEE_EBADPARM;
    int deq2 = (mode != 3);
    uint32_t tile_bytes = (mode == 1) ? 10240u : 16384u;
    uint32_t n_ktiles   = (uint32_t)K / K_TILE;
    uint32_t n_ntiles_g = (uint32_t)mi / HMX_TILE_N;
    uint32_t n_ktiles_d = (uint32_t)mi / K_TILE;
    uint32_t n_ntiles_d = (uint32_t)K / HMX_TILE_N;
    if (n_ktiles_d == 0) return AEE_EBADPARM;
    size_t gate_bytes = (size_t)n_ntiles_g * n_ktiles * tile_bytes;
    size_t down_bytes = (size_t)n_ntiles_d * n_ktiles_d * tile_bytes;
    size_t exp_bytes  = 2u * gate_bytes + down_bytes;
    if (A_fp16Len < K || (size_t)B_q2sLen < 8u * exp_bytes ||
        gsLen < 24 || weightsLen < 8 || OUT_fp16Len < K) return AEE_EBADPARM;

    size_t x_tiles_bytes = (size_t)n_ktiles * 32768u;
    size_t off_a_tmp  = (x_tiles_bytes + 4095u) & ~4095u;
    size_t off_act_tile = off_a_tmp + 32768u;
    size_t off_b      = off_act_tile + 32768u;
    size_t off_scales = off_b + 65536u;
    size_t off_c_hmx  = off_scales + 4096u;
    size_t off_c_tmp  = off_c_hmx + 4096u;
    size_t off_acc    = off_c_tmp + 4096u;
    size_t off_g      = (off_acc + 4096u + 127u) & ~127u;
    size_t off_u      = off_g + (size_t)mi * 2u;
    size_t off_act    = off_u + (size_t)mi * 2u;
    size_t off_y      = off_act + (size_t)mi * 2u;
    size_t off_out    = (off_y + (size_t)K * 2u + 127u) & ~127u;
    size_t total_vtcm = off_out + (size_t)K * 4u;
    if (total_vtcm > VTCM_REQ) return AEE_ENOMEMORY;

    unsigned int *hmx_busy = NULL;
    compute_res_hmx_mutex_t hmx_mutex;
    memset(&hmx_mutex, 0, sizeof(hmx_mutex));
    bool locked = false;
    int rc = AEE_SUCCESS;
    if (g_lkind == LOCK_4) {
        rc = HAP_compute_res_hmx_lock4(g_ctx_id, &hmx_busy, 100000);
        if (rc == AEE_SUCCESS && hmx_busy) { *hmx_busy = 1U; locked = true; }
    } else if (g_lkind == LOCK_3) {
        rc = HAP_compute_res_hmx_lock3(g_ctx_id, HAP_COMPUTE_RES_HMX_NON_SHARED, &hmx_mutex, 100000);
        if (rc == AEE_SUCCESS && hmx_mutex.lock) { hmx_mutex.lock(hmx_mutex.mutex); locked = true; }
    } else {
        rc = HAP_compute_res_hmx_lock(g_ctx_id);
        if (rc == AEE_SUCCESS) locked = true;
    }
    if (!locked) return rc != AEE_SUCCESS ? rc : AEE_EFAILED;

    uint8_t *vtcm_x_tiles = g_vtcm;
    uint8_t *vtcm_a_tmp   = g_vtcm + off_a_tmp;
    uint8_t *vtcm_act_tile = g_vtcm + off_act_tile;
    uint8_t *vtcm_b       = g_vtcm + off_b;
    uint8_t *vtcm_scales  = g_vtcm + off_scales;
    uint8_t *vtcm_c_hmx   = g_vtcm + off_c_hmx;
    uint8_t *vtcm_c_tmp   = g_vtcm + off_c_tmp;
    uint8_t *vtcm_acc     = g_vtcm + off_acc;
    __fp16  *g_out        = (__fp16 *)(g_vtcm + off_g);
    __fp16  *u_out        = (__fp16 *)(g_vtcm + off_u);
    __fp16  *act_out      = (__fp16 *)(g_vtcm + off_act);
    __fp16  *y_out        = (__fp16 *)(g_vtcm + off_y);
    float   *out_f        = (float *)(g_vtcm + off_out);

    hmx_mit_init_unit_scales(vtcm_scales);
    hmx_mit_set_bias(vtcm_scales);

    /* pack x once (shared by gate and up for all 8 experts) */
    moe_pack_act_m1(vtcm_x_tiles, vtcm_a_tmp, (const __fp16 *)A_fp16, (uint32_t)K);

    {
        float zbuf[64] __attribute__((aligned(128)));
        for (int j = 0; j < 64; j++) zbuf[j] = 0.0f;
        for (uint32_t i = 0; i < (uint32_t)K; i += 64u) hvx_store_bytes(out_f + i, zbuf, 256);
    }

    if (mode == 1 && !g_fp8_lut_ready) build_fp8_lut();
    const uint8_t *b_base = (const uint8_t *)B_q2s;

    for (int e = 0; e < 8; e++) {
        const uint8_t *bg = b_base + (size_t)e * exp_bytes;
        const uint8_t *bu = bg + gate_bytes;
        const uint8_t *bd = bu + gate_bytes;
        float gs_g = gs[3 * e + 0];
        float gs_u = gs[3 * e + 1];
        float gs_d = gs[3 * e + 2];
        float w = weights[e];

        moe_gemm_m1(vtcm_x_tiles, bg, n_ntiles_g, n_ktiles,
                    vtcm_b, vtcm_c_hmx, vtcm_c_tmp, vtcm_acc, g_out, (uint32_t)mi, gs_g,
                    tile_bytes, mode == 1, deq2);
        moe_gemm_m1(vtcm_x_tiles, bu, n_ntiles_g, n_ktiles,
                    vtcm_b, vtcm_c_hmx, vtcm_c_tmp, vtcm_acc, u_out, (uint32_t)mi, gs_u,
                    tile_bytes, mode == 1, deq2);

        moe_silu_mul_vtcm(act_out, g_out, u_out, (uint32_t)mi);

        moe_pack_act_m1(vtcm_act_tile, vtcm_a_tmp, act_out, (uint32_t)mi);

        moe_gemm_m1(vtcm_act_tile, bd, n_ntiles_d, n_ktiles_d,
                    vtcm_b, vtcm_c_hmx, vtcm_c_tmp, vtcm_acc, y_out, (uint32_t)K, gs_d,
                    tile_bytes, mode == 1, deq2);

        moe_wsum_vtcm(out_f, y_out, w, (uint32_t)K);
    }

    {
        __fp16 *out_h = (__fp16 *)OUT_fp16;
        __fp16 hb[64] __attribute__((aligned(128)));
        for (uint32_t i = 0; i < (uint32_t)K; i += 64u) {
            HVX_Vector a0 = *(const HVX_Vector *)(out_f + i);
            HVX_Vector a1 = *(const HVX_Vector *)(out_f + i + 32);
            *(HVX_Vector *)hb = Q6_Vhf_vcvt_VsfVsf(a0, a1);
            memcpy(out_h + i, hb, 128);
        }
    }

    if (locked) {
        if (g_lkind == LOCK_4) {
            if (hmx_busy) *hmx_busy = 0U;
            HAP_compute_res_hmx_unlock4(g_ctx_id, hmx_busy);
        } else if (g_lkind == LOCK_3) {
            if (hmx_mutex.unlock) hmx_mutex.unlock(hmx_mutex.mutex);
            HAP_compute_res_hmx_unlock3(g_ctx_id, HAP_COMPUTE_RES_HMX_NON_SHARED, &hmx_mutex);
        } else {
            HAP_compute_res_hmx_unlock(g_ctx_id);
        }
    }
    return rc;
}

/* ------------------------------------------------------------------ */
/* M-batched (prefill) fused MoE layer: A is M x K, OUT is M x K,
 * weights is M x 8 (per-token router weights). Weights are streamed once per
 * chunk of up to 128 rows, so a 128-token prefill reads the 12.6 MB blob once
 * instead of 128 times.
 */

/* dst (row-strided fp16) = fp16(acc * gs) for nrows rows of a 32x64 tile. */
static inline void hvx_store_tile_scaled(__fp16 *dst, const uint8_t *src, uint32_t row_stride,
                                         uint32_t nrows, uint16_t gs_bits) {
    const HVX_Vector *vs = (const HVX_Vector *)src;
    HVX_Vector vg = Q6_Vh_vsplat_R(gs_bits);
    for (uint32_t r = 0; r < nrows; r++) {
        *(HVX_Vector *)(dst + (size_t)r * row_stride) = Q6_Vhf_vmpy_VhfVhf(vs[r], vg);
    }
}

/* out_f (row-strided fp32) += w[row] * fp16(acc * gs) for nrows rows of a 32x64 tile.
 * wrow points at row 0's router weight for this expert; wstride is the float
 * stride between rows (8 for the M x 8 weights layout). */
static inline void hvx_wsum_tile32(float *out_f, const uint8_t *src, uint32_t row_stride,
                                   uint32_t nrows, const float *wrow, uint32_t wstride,
                                   uint16_t gs_bits) {
    const HVX_Vector *vs = (const HVX_Vector *)src;
    HVX_Vector vg = Q6_Vh_vsplat_R(gs_bits);
    for (uint32_t r = 0; r < nrows; r++) {
        HVX_Vector y = Q6_Vhf_vmpy_VhfVhf(vs[r], vg);
        HVX_VectorPair yp = Q6_Wsf_vcvt_Vhf(y);
        HVX_Vector *a = (HVX_Vector *)(out_f + (size_t)r * row_stride);
        if (wrow) {
            float w = wrow[(size_t)r * wstride];
            uint32_t wb;
            memcpy(&wb, &w, 4);
            HVX_Vector vw = Q6_V_vsplat_R(wb);
            a[0] = Q6_Vsf_vadd_VsfVsf(a[0], Q6_Vsf_vmpy_VsfVsf(vw, Q6_V_lo_W(yp)));
            a[1] = Q6_Vsf_vadd_VsfVsf(a[1], Q6_Vsf_vmpy_VsfVsf(vw, Q6_V_hi_W(yp)));
        } else {
            a[0] = Q6_Vsf_vadd_VsfVsf(a[0], Q6_V_lo_W(yp));
            a[1] = Q6_Vsf_vadd_VsfVsf(a[1], Q6_V_hi_W(yp));
        }
    }
}

/* Interleave a 32-row block of strided fp16 rows straight into HMX activation
 * tiles, without a 32 KB staging copy: row r comes from src + r*row_stride,
 * rows >= nrows_valid are zero. Same output as
 * hmx_mit_interleave_act_32xK(dst, a_contiguous_32xK). */
static void hmx_mit_interleave_act_32xK_strided(
    uint8_t * restrict vtcm_dst,
    const __fp16 * restrict src,
    uint32_t row_stride,
    uint32_t nrows_valid,
    uint32_t k_tile
) {
    const uint32_t row_vecs = k_tile >> 6;
    const HVX_Vector vzero = Q6_V_vzero();
    for (uint32_t r1 = 0; r1 < 16U; r1++) {
        const HVX_Vector *pv0 = (const HVX_Vector *)(src + (size_t)(2U * r1 + 0U) * row_stride);
        const HVX_Vector *pv1 = (const HVX_Vector *)(src + (size_t)(2U * r1 + 1U) * row_stride);
        int v0ok = (2U * r1 + 0U) < nrows_valid;
        int v1ok = (2U * r1 + 1U) < nrows_valid;
        for (uint32_t cv = 0; cv < row_vecs; cv++) {
            HVX_Vector v0 = v0ok ? pv0[cv] : vzero;
            HVX_Vector v1 = v1ok ? pv1[cv] : vzero;
            HVX_VectorPair vp = Q6_W_vshuff_VVR(v1, v0, -2);
            HVX_Vector *t0 = (HVX_Vector *)(vtcm_dst + (size_t)(2U * cv + 0U) * HMX_FP16_TILE_SIZE);
            HVX_Vector *t1 = (HVX_Vector *)(vtcm_dst + (size_t)(2U * cv + 1U) * HMX_FP16_TILE_SIZE);
            t0[r1] = Q6_V_lo_W(vp);
            t1[r1] = Q6_V_hi_W(vp);
        }
    }
}

/* row r of an M x n fp16 VTCM block *= (wrow[r*wstride] * gs). */
static inline void moe_scale_rows_vtcm(__fp16 *buf, const float *wrow, uint32_t wstride,
                                       float gs, uint32_t nrows, uint32_t n) {
    for (uint32_t r = 0; r < nrows; r++) {
        float s = wrow[(size_t)r * wstride] * gs;
        uint32_t sb;
        memcpy(&sb, &s, 4);
        HVX_Vector vs = Q6_V_vsplat_R(sb);
        __fp16 *p = buf + (size_t)r * n;
        for (uint32_t i = 0; i < n; i += 64u) {
            HVX_VectorPair hp = Q6_Wsf_vcvt_Vhf(*(const HVX_Vector *)(p + i));
            HVX_Vector lo = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(hp), vs);
            HVX_Vector hi = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(hp), vs);
            *(HVX_Vector *)(p + i) = moe_cvt2_sat_h(lo, hi);
        }
    }
}

/* Pack M rows of Kd fp16 activations into n_ktiles x n_mtiles 32x512 HMX tiles
 * (rows >= M zero-padded; the pad rows are never read back). No staging
 * buffer: the interleave reads the strided source directly. */
static void moe_pack_act_mb(uint8_t *dst_tiles, const __fp16 *a, uint32_t M, uint32_t Kd) {
    uint32_t n_ktiles = Kd / K_TILE;
    uint32_t n_mtiles = (M + HMX_TILE_M - 1u) / HMX_TILE_M;
    for (uint32_t kti = 0; kti < n_ktiles; kti++) {
        for (uint32_t mi = 0; mi < n_mtiles; mi++) {
            uint32_t row0 = mi * HMX_TILE_M;
            uint32_t nv = (M > row0) ? (M - row0) : 0u;
            if (nv > HMX_TILE_M) nv = HMX_TILE_M;
            uint8_t *dst_a = dst_tiles + ((size_t)kti * n_mtiles + mi) * 32768u;
            hmx_mit_interleave_act_32xK_strided(dst_a,
                a + (size_t)row0 * Kd + (size_t)kti * K_TILE, Kd, nv, K_TILE);
        }
    }
}

/* M-batched GEMM: C[M x N] = gs * (A[M x K] @ dequant_q2s(B)).
 * a_tiles: n_ktiles x n_mtiles tiles; vtcm_acc: n_mtiles tiles of 4 KB.
 * If out_f != NULL the result is fused with the router weight: out_f += w[r] * C
 * (fp32, row stride N, per-row weights wrow with stride wstride) instead of
 * writing fp16 C to c_out. */
static void moe_gemm_mb(
    const uint8_t *a_tiles, uint32_t n_mtiles,
    const uint8_t *b, uint32_t n_ntiles, uint32_t n_ktiles,
    uint8_t *vtcm_b, uint8_t *vtcm_c_hmx, uint8_t *vtcm_c_tmp, uint8_t *vtcm_acc,
    __fp16 *c_out, uint32_t M, uint32_t N, float gs,
    uint32_t tile_bytes, int compressed, int deq_ver,
    float *out_f, const float *wrow, uint32_t wstride
) {
    const uint32_t n_sub_k = K_TILE / HMX_FP16_TILE_N_COLS; /* 16 */
    __fp16 gsh = (__fp16)gs;
    uint16_t gsb;
    memcpy(&gsb, &gsh, 2);
    size_t total_btiles = (size_t)n_ntiles * (size_t)n_ktiles;
    for (uint32_t ni = 0; ni < n_ntiles; ni++) {
        for (uint32_t kti = 0; kti < n_ktiles; kti++) {
            size_t bt_idx = (size_t)ni * n_ktiles + kti;
            if (bt_idx + 1 < total_btiles) {
                const uint8_t *next_b = b + (bt_idx + 1) * tile_bytes;
                Q6_l2fetch_AP((void *)next_b, ((2560ULL << 32) | (2560ULL << 16) | 8ULL) & 0xFFFFFFFFFFFFULL);
            }
            if (compressed)
                hvx_dequant_q2f8_tile_to_vtcm_vec(vtcm_b, b + bt_idx * tile_bytes);
            else if (deq_ver == 1)
                hvx_dequant_q2_tile_to_vtcm_scaled_vec(vtcm_b, b + bt_idx * tile_bytes);
            else
                hvx_dequant_q2_tile_to_vtcm_scaled_vec2(vtcm_b, b + bt_idx * tile_bytes);
            for (uint32_t mi = 0; mi < n_mtiles; mi++) {
                uint8_t *a_tile = (uint8_t *)(a_tiles + ((size_t)kti * n_mtiles + mi) * 32768u);
                uint8_t *acc_tile = vtcm_acc + (size_t)mi * 4096u;
                uint8_t *deint_dst = (kti == 0) ? acc_tile : vtcm_c_tmp;
                hmx_mit_mpy_32x32(a_tile, vtcm_b,          vtcm_c_hmx,          n_sub_k);
                hmx_mit_mpy_32x32(a_tile, vtcm_b + 32768u, vtcm_c_hmx + 2048u,  n_sub_k);
                hmx_mit_deinterleave_32x64(deint_dst, vtcm_c_hmx, vtcm_c_hmx + 2048u);
                if (kti > 0) hvx_add_fp16_32x64(acc_tile, vtcm_c_tmp);
            }
        }
        for (uint32_t mi = 0; mi < n_mtiles; mi++) {
            uint32_t row0 = mi * HMX_TILE_M;
            uint32_t nrows = M - row0;
            if (nrows > HMX_TILE_M) nrows = HMX_TILE_M;
            uint8_t *acc_tile = vtcm_acc + (size_t)mi * 4096u;
            if (out_f) {
                hvx_wsum_tile32(out_f + (size_t)row0 * N + (size_t)ni * HMX_TILE_N, acc_tile,
                                N, nrows, wrow ? (wrow + (size_t)row0 * wstride) : NULL, wstride, gsb);
            } else {
                hvx_store_tile_scaled(c_out + (size_t)row0 * N + (size_t)ni * HMX_TILE_N, acc_tile,
                                      N, nrows, gsb);
            }
        }
    }
}

static int moe_layer_m_core(
    const unsigned short *A_fp16, int A_fp16Len,
    const unsigned char *B_q2s, int B_q2sLen,
    const float *gs, int gsLen,
    const float *weights, int weightsLen,
    int K, int mi, int M, int mode, int do_prof,
    float *PROF, int PROFLen,
    unsigned short *OUT_fp16, int OUT_fp16Len,
    int n_exp, int wstride
) {
    int deq_ver = 1;
    if (g_ctx_id == 0 || !g_vtcm) {
        int dummy = 0;
        int orc = hmx_prefill_open_session(&dummy);
        if (orc != AEE_SUCCESS) return orc;
    }
    if (K <= 0 || mi <= 0 || M <= 0 || (K % (int)K_TILE) != 0 || (mi % 64) != 0 || (K & 63)) return AEE_EBADPARM;
    /* mode: 0 = fp16-scale tiles (v1 dequant), 1 = fp8 tiles, 2 = fp16-scale
     * tiles with the vec2 dequant (vmpy_hf, tree shifts). */
    if (mode == 3) deq_ver = 1;   /* legacy vec dequant for A/B */
    uint32_t tile_bytes = (mode == 1) ? 10240u : 16384u;
    uint32_t n_ktiles   = (uint32_t)K / K_TILE;
    uint32_t n_ntiles_g = (uint32_t)mi / HMX_TILE_N;
    uint32_t n_ktiles_d = (uint32_t)mi / K_TILE;
    uint32_t n_ntiles_d = (uint32_t)K / HMX_TILE_N;
    if (n_ktiles_d == 0) return AEE_EBADPARM;
    size_t gate_bytes = (size_t)n_ntiles_g * n_ktiles * tile_bytes;
    size_t down_bytes = (size_t)n_ntiles_d * n_ktiles_d * tile_bytes;
    size_t exp_bytes  = 2u * gate_bytes + down_bytes;
    if (A_fp16Len < M * K || (size_t)B_q2sLen < (size_t)n_exp * exp_bytes ||
        gsLen < 3 * n_exp || weightsLen < M * wstride || OUT_fp16Len < M * K) return AEE_EBADPARM;

    /* Pick the largest chunk (<= 128 rows, whole 32-row HMX tiles) whose VTCM
     * layout fits. M < 32 still needs one 32-row tile (rows >= M are padded). */
    uint32_t chunk = 0;
    size_t off_b = 0, off_scales = 0, off_c_hmx = 0, off_c_tmp = 0, off_acc = 0;
    size_t off_g = 0, off_u = 0, off_out = 0, total_vtcm = 0, off_a_tmp = 0, off_act_tile = 0;
    uint32_t max_nmt = (((uint32_t)M > 128u ? 128u : (uint32_t)M) + HMX_TILE_M - 1u) / HMX_TILE_M;
    for (uint32_t nmt = max_nmt; nmt >= 1u; nmt--) {
        uint32_t c = nmt * HMX_TILE_M;
        if (c > (uint32_t)M) c = (uint32_t)M;
        size_t x_tiles_bytes = (size_t)n_ktiles * nmt * 32768u;
        size_t act_tiles_bytes = (size_t)n_ktiles_d * nmt * 32768u;
        size_t o_a_tmp   = (x_tiles_bytes + act_tiles_bytes + 4095u) & ~4095u;
        size_t o_b       = o_a_tmp;
        size_t o_scales  = o_b + 65536u;
        size_t o_c_hmx   = o_scales + 4096u;
        size_t o_c_tmp   = o_c_hmx + 8192u;
        size_t o_acc     = o_c_tmp + 4096u;
        size_t o_g       = (o_acc + (size_t)nmt * 4096u + 127u) & ~127u;
        size_t o_u       = o_g + (size_t)c * (size_t)mi * 2u;
        size_t o_out     = (o_u + (size_t)c * (size_t)mi * 2u + 127u) & ~127u;
        size_t tot       = o_out + (size_t)c * (size_t)K * 4u;
        if (tot <= VTCM_REQ) {
            chunk = c;
            off_a_tmp = o_a_tmp; off_b = o_b; off_scales = o_scales; off_c_hmx = o_c_hmx;
            off_c_tmp = o_c_tmp; off_acc = o_acc; off_g = o_g; off_u = o_u; off_out = o_out;
            off_act_tile = (x_tiles_bytes + 4095u) & ~4095u;
            total_vtcm = tot;
            break;
        }
    }
    if (chunk == 0) return AEE_ENOMEMORY;

    unsigned int *hmx_busy = NULL;
    compute_res_hmx_mutex_t hmx_mutex;
    memset(&hmx_mutex, 0, sizeof(hmx_mutex));
    bool locked = false;
    int rc = AEE_SUCCESS;
    if (g_lkind == LOCK_4) {
        rc = HAP_compute_res_hmx_lock4(g_ctx_id, &hmx_busy, 100000);
        if (rc == AEE_SUCCESS && hmx_busy) { *hmx_busy = 1U; locked = true; }
    } else if (g_lkind == LOCK_3) {
        rc = HAP_compute_res_hmx_lock3(g_ctx_id, HAP_COMPUTE_RES_HMX_NON_SHARED, &hmx_mutex, 100000);
        if (rc == AEE_SUCCESS && hmx_mutex.lock) { hmx_mutex.lock(hmx_mutex.mutex); locked = true; }
    } else {
        rc = HAP_compute_res_hmx_lock(g_ctx_id);
        if (rc == AEE_SUCCESS) locked = true;
    }
    if (!locked) return rc != AEE_SUCCESS ? rc : AEE_EFAILED;

    uint8_t *vtcm_x_tiles = g_vtcm;
    uint8_t *vtcm_act_tile = g_vtcm + off_act_tile;
    uint8_t *vtcm_b       = g_vtcm + off_b;
    uint8_t *vtcm_scales  = g_vtcm + off_scales;
    uint8_t *vtcm_c_hmx   = g_vtcm + off_c_hmx;
    uint8_t *vtcm_c_tmp   = g_vtcm + off_c_tmp;
    uint8_t *vtcm_acc     = g_vtcm + off_acc;
    __fp16  *g_out        = (__fp16 *)(g_vtcm + off_g);
    __fp16  *u_out        = (__fp16 *)(g_vtcm + off_u);
    float   *out_f        = (float *)(g_vtcm + off_out);

    hmx_mit_init_unit_scales(vtcm_scales);
    hmx_mit_set_bias(vtcm_scales);
    if (mode == 1 && !g_fp8_lut_ready) build_fp8_lut();
    const uint8_t *b_base = (const uint8_t *)B_q2s;
    __fp16 *out_h = (__fp16 *)OUT_fp16;

    float t_pack = 0.0f, t_gate = 0.0f, t_up = 0.0f, t_silu = 0.0f,
          t_packact = 0.0f, t_down = 0.0f, t_final = 0.0f;
    const float tick_ms = 1.0f / 19200.0f; /* 19.2 MHz qtimer */
    uint64_t t_entry = do_prof ? moe_tick() : 0;

    for (int c0 = 0; c0 < M; c0 += (int)chunk) {
        uint32_t rows = (uint32_t)(M - c0);
        if (rows > chunk) rows = chunk;
        uint32_t nmt = (rows + HMX_TILE_M - 1u) / HMX_TILE_M;
        uint64_t t0 = do_prof ? moe_tick() : 0;

        /* pack the chunk's activations once (shared by gate/up of all experts) */
        moe_pack_act_mb(vtcm_x_tiles, (const __fp16 *)A_fp16 + (size_t)c0 * K, rows, (uint32_t)K);

        /* zero the fp32 accumulator (one flat loop, 128 B per store) */
        {
            HVX_Vector *o = (HVX_Vector *)out_f;
            HVX_Vector vz = Q6_V_vzero();
            uint32_t nvec = (rows * (uint32_t)K) >> 5;   /* 32 floats per vector */
            for (uint32_t i = 0; i < nvec; i++) o[i] = vz;
        }
        if (do_prof) t_pack += (float)(moe_tick() - t0) * tick_ms;

        for (int e = 0; e < n_exp; e++) {
            const uint8_t *bg = b_base + (size_t)e * exp_bytes;
            const uint8_t *bu = bg + gate_bytes;
            const uint8_t *bd = bu + gate_bytes;
            float gs_g = gs[3 * e + 0];
            float gs_u = gs[3 * e + 1];
            float gs_d = gs[3 * e + 2];
            const float *wt_e = weights + (size_t)c0 * (size_t)wstride + e; /* stride wstride over rows */

            uint64_t ta = do_prof ? moe_tick() : 0;
            moe_gemm_mb(vtcm_x_tiles, nmt, bg, n_ntiles_g, n_ktiles,
                        vtcm_b, vtcm_c_hmx, vtcm_c_tmp, vtcm_acc, g_out, rows, (uint32_t)mi, gs_g,
                        tile_bytes, (mode == 1), deq_ver, NULL, NULL, 8u);
            uint64_t tb = do_prof ? moe_tick() : 0;
            if (do_prof) t_gate += (float)(tb - ta) * tick_ms;

            moe_gemm_mb(vtcm_x_tiles, nmt, bu, n_ntiles_g, n_ktiles,
                        vtcm_b, vtcm_c_hmx, vtcm_c_tmp, vtcm_acc, u_out, rows, (uint32_t)mi, gs_u,
                        tile_bytes, (mode == 1), deq_ver, NULL, NULL, 8u);
            uint64_t tc = do_prof ? moe_tick() : 0;
            if (do_prof) t_up += (float)(tc - tb) * tick_ms;

            /* act = silu(g) * u in place over g (both M x mi in VTCM) */
            moe_silu_mul_vtcm(g_out, g_out, u_out, rows * (uint32_t)mi);
            /* fold the down projection's global scale AND this token's router
             * weight into the activation: rows*mi elements instead of the
             * rows*K fp32 weighted-sum that would otherwise multiply per
             * output column. The down epilogue then only converts and adds. */
            moe_scale_rows_vtcm(g_out, wt_e, (uint32_t)wstride, gs_d, rows, (uint32_t)mi);
            uint64_t td = do_prof ? moe_tick() : 0;
            if (do_prof) t_silu += (float)(td - tc) * tick_ms;

            moe_pack_act_mb(vtcm_act_tile, g_out, rows, (uint32_t)mi);
            uint64_t te = do_prof ? moe_tick() : 0;
            if (do_prof) t_packact += (float)(te - td) * tick_ms;

            /* down: gs and w already folded into act, so this is a plain
             * fp32 accumulation of the fp16 tile result into out_f */
            moe_gemm_mb(vtcm_act_tile, nmt, bd, n_ntiles_d, n_ktiles_d,
                        vtcm_b, vtcm_c_hmx, vtcm_c_tmp, vtcm_acc, NULL, rows, (uint32_t)K, 1.0f,
                        tile_bytes, (mode == 1), deq_ver, out_f, NULL, 8u);
            uint64_t tf = do_prof ? moe_tick() : 0;
            if (do_prof) t_down += (float)(tf - te) * tick_ms;
        }

        /* final fp32 -> fp16 conversion of the chunk */
        uint64_t tg = do_prof ? moe_tick() : 0;
        {
            __fp16 hb[64] __attribute__((aligned(128)));
            uint32_t total = rows * (uint32_t)K;
            for (uint32_t i = 0; i < total; i += 64u) {
                HVX_Vector a0 = *(const HVX_Vector *)(out_f + i);
                HVX_Vector a1 = *(const HVX_Vector *)(out_f + i + 32);
                *(HVX_Vector *)hb = moe_cvt2_sat_h(a0, a1);
                hvx_store_bytes(out_h + (size_t)c0 * K + i, hb, 128);
            }
        }
        if (do_prof) t_final += (float)(moe_tick() - tg) * tick_ms;
    }

    if (do_prof && PROF && PROFLen >= 8) {
        PROF[0] = t_pack; PROF[1] = t_gate; PROF[2] = t_up; PROF[3] = t_silu;
        PROF[4] = t_packact; PROF[5] = t_down; PROF[6] = t_final;
        PROF[7] = (float)(moe_tick() - t_entry) * tick_ms;   /* true DSP wall time */
    }
    if (locked) {
        if (g_lkind == LOCK_4) {
            if (hmx_busy) *hmx_busy = 0U;
            HAP_compute_res_hmx_unlock4(g_ctx_id, hmx_busy);
        } else if (g_lkind == LOCK_3) {
            if (hmx_mutex.unlock) hmx_mutex.unlock(hmx_mutex.mutex);
            HAP_compute_res_hmx_unlock3(g_ctx_id, HAP_COMPUTE_RES_HMX_NON_SHARED, &hmx_mutex);
        } else {
            HAP_compute_res_hmx_unlock(g_ctx_id);
        }
    }
    (void)total_vtcm;
    return rc;
}

int hmx_prefill_moe_layer_m(
    const unsigned short *A_fp16, int A_fp16Len,
    const unsigned char *B_q2s, int B_q2sLen,
    const float *gs, int gsLen,
    const float *weights, int weightsLen,
    int K, int mi, int M, int mode, int do_prof,
    float *PROF, int PROFLen,
    unsigned short *OUT_fp16, int OUT_fp16Len
) {
    return moe_layer_m_core(A_fp16, A_fp16Len, B_q2s, B_q2sLen, gs, gsLen,
                            weights, weightsLen, K, mi, M, mode, do_prof,
                            PROF, PROFLen, OUT_fp16, OUT_fp16Len, 8, 8);
}

/* Single expert, M rows, one router weight per row folded in:
 * OUT[m] = weights[m] * MoE_e(A[m]); gs = 3 floats (gate, up, down). */
int hmx_prefill_moe_expert_m(
    const unsigned short *A_fp16, int A_fp16Len,
    const unsigned char *B_q2s, int B_q2sLen,
    const float *gs, int gsLen,
    const float *weights, int weightsLen,
    int K, int mi, int M, int mode, int do_prof,
    float *PROF, int PROFLen,
    unsigned short *OUT_fp16, int OUT_fp16Len
) {
    return moe_layer_m_core(A_fp16, A_fp16Len, B_q2s, B_q2sLen, gs, gsLen,
                            weights, weightsLen, K, mi, M, mode, do_prof,
                            PROF, PROFLen, OUT_fp16, OUT_fp16Len, 1, 1);
}

/* ------------------------------------------------------------------ */
/* Host-timed microbenchmarks: op 0 = raw read sum (hvx), 1 = dequant all
 * tiles (fp16 scales), 2 = HMX mpy only over all tiles (one tile dequantized
 * once), 3 = one 512x2048 matrix (32 tiles) dequant+mpy back-to-back,
 * 4 = dequant all tiles (fp8 compressed).  n_iter repeats the op inside the
 * DSP so the host timer amortizes the FastRPC round trip. */
int hmx_prefill_moe_bench(
    const unsigned char *B, int BLen,
    int K, int mi, int op, int n_iter,
    int *out_sum, int out_sumLen
) {
    if (g_ctx_id == 0 || !g_vtcm) {
        int dummy = 0;
        int orc = hmx_prefill_open_session(&dummy);
        if (orc != AEE_SUCCESS) return orc;
    }
    if (K <= 0 || mi <= 0 || (K % (int)K_TILE) != 0 || (mi % 64) != 0 || (K & 63)) return AEE_EBADPARM;
    uint32_t n_ktiles   = (uint32_t)K / K_TILE;
    uint32_t n_ntiles_g = (uint32_t)mi / HMX_TILE_N;
    uint32_t n_ktiles_d = (uint32_t)mi / K_TILE;
    uint32_t n_ntiles_d = (uint32_t)K / HMX_TILE_N;
    if (n_ktiles_d == 0) return AEE_EBADPARM;
    size_t tiles_per_exp = 2u * (size_t)n_ntiles_g * n_ktiles
                         + (size_t)n_ntiles_d * n_ktiles_d;
    size_t total_tiles = 8u * tiles_per_exp;
    size_t tile_bytes = (op == 4 || op == 7 || op == 11 || op == 15 || op == 16) ? 10240u : 16384u;
    if ((size_t)BLen < total_tiles * tile_bytes) return AEE_EBADPARM;

    /* VTCM layout: x tiles (n_ktiles * 32KB), b tile 64KB, c 8KB */
    uint8_t *vtcm_x_tiles = g_vtcm;
    uint8_t *vtcm_b = g_vtcm + (((size_t)n_ktiles * 32768u + 4095u) & ~(size_t)4095u);
    uint8_t *vtcm_b2 = vtcm_b + 65536u;
    uint8_t *vtcm_c_hmx = vtcm_b2 + 65536u;
    uint8_t *vtcm_a_tmp = vtcm_c_hmx + 8192u;
    size_t need = (size_t)(vtcm_a_tmp - g_vtcm) + 32768u;
    if (need > VTCM_REQ) return AEE_ENOMEMORY;

    if ((op == 4 || op == 7 || op == 11 || op == 15 || op == 16) && !g_fp8_lut_ready) build_fp8_lut();
    if (op != 0) {
        /* put something in the A tiles */
        moe_pack_act_m1(vtcm_x_tiles, vtcm_a_tmp, (const __fp16 *)vtcm_a_tmp, (uint32_t)K);
    }
    if (op == 2 || op == 3)
        hvx_dequant_q2_tile_to_vtcm_scaled_vec(vtcm_b, B);

    unsigned int *hmx_busy = NULL;
    compute_res_hmx_mutex_t hmx_mutex;
    memset(&hmx_mutex, 0, sizeof(hmx_mutex));
    bool locked = false;
    int rc = AEE_SUCCESS;
    if (g_lkind == LOCK_4) {
        rc = HAP_compute_res_hmx_lock4(g_ctx_id, &hmx_busy, 100000);
        if (rc == AEE_SUCCESS && hmx_busy) { *hmx_busy = 1U; locked = true; }
    } else if (g_lkind == LOCK_3) {
        rc = HAP_compute_res_hmx_lock3(g_ctx_id, HAP_COMPUTE_RES_HMX_NON_SHARED, &hmx_mutex, 100000);
        if (rc == AEE_SUCCESS && hmx_mutex.lock) { hmx_mutex.lock(hmx_mutex.mutex); locked = true; }
    } else {
        rc = HAP_compute_res_hmx_lock(g_ctx_id);
        if (rc == AEE_SUCCESS) locked = true;
    }
    if (!locked) return rc != AEE_SUCCESS ? rc : AEE_EFAILED;

    uint32_t sink = 0;
    for (int it = 0; it < n_iter; it++) {
        if (op == 0) {
            sink += hvx_sum_blob(B, total_tiles * 16384u);
        } else if (op == 1) {
            for (size_t i = 0; i < total_tiles; i++)
                hvx_dequant_q2_tile_to_vtcm_scaled_vec(vtcm_b, B + i * 16384u);
            sink += vtcm_b[0];
        } else if (op == 2) {
            for (size_t i = 0; i < total_tiles; i++)
                hmx_mpy_tile_only(vtcm_x_tiles, vtcm_b, vtcm_c_hmx, 16u);
            sink += vtcm_c_hmx[0];
        } else if (op == 3) {
            for (uint32_t r = 0; r < 32u; r++) {
                hvx_dequant_q2_tile_to_vtcm_scaled_vec(vtcm_b, B + (r & 31u) * 16384u);
                hmx_mpy_tile_only(vtcm_x_tiles, vtcm_b, vtcm_c_hmx, 16u);
            }
            sink += vtcm_c_hmx[0];
        } else if (op == 4) {
            for (size_t i = 0; i < total_tiles; i++)
                hvx_dequant_q2f8_tile_to_vtcm_vec(vtcm_b, B + i * 10240u);
            sink += vtcm_b[0];
        } else if (op == 5) {
            /* dequant all tiles WITH the l2fetch prefetch the layer uses */
            for (size_t i = 0; i < total_tiles; i++) {
                if (i + 1 < total_tiles)
                    Q6_l2fetch_AP((void *)(B + (i + 1) * 16384u),
                                  ((2560ULL << 32) | (2560ULL << 16) | 8ULL) & 0xFFFFFFFFFFFFULL);
                hvx_dequant_q2_tile_to_vtcm_scaled_vec(vtcm_b, B + i * 16384u);
            }
            sink += vtcm_b[0];
        } else if (op == 6) {
            /* full inner loop: prefetch + dequant + 2x hmx mpy + deinterleave,
             * 384 tiles (the exact work of 24 matrices minus silu/pack/store) */
            for (size_t i = 0; i < total_tiles; i++) {
                if (i + 1 < total_tiles)
                    Q6_l2fetch_AP((void *)(B + (i + 1) * 16384u),
                                  ((2560ULL << 32) | (2560ULL << 16) | 8ULL) & 0xFFFFFFFFFFFFULL);
                hvx_dequant_q2_tile_to_vtcm_scaled_vec(vtcm_b, B + i * 16384u);
                hmx_mpy_tile_only(vtcm_x_tiles, vtcm_b, vtcm_c_hmx, 16u);
            }
            sink += vtcm_c_hmx[0];
        } else if (op == 7) {
            /* fp8 compressed tiles with prefetch + hmx */
            for (size_t i = 0; i < total_tiles; i++) {
                if (i + 1 < total_tiles)
                    Q6_l2fetch_AP((void *)(B + (i + 1) * 10240u),
                                  ((2560ULL << 32) | (2560ULL << 16) | 8ULL) & 0xFFFFFFFFFFFFULL);
                hvx_dequant_q2f8_tile_to_vtcm_vec(vtcm_b, B + i * 10240u);
                hmx_mpy_tile_only(vtcm_x_tiles, vtcm_b, vtcm_c_hmx, 16u);
            }
            sink += vtcm_c_hmx[0];
        } else if (op == 8) {
            /* full per-tile body of moe_gemm_m1: prefetch, dequant, 2 mpy,
             * deinterleave, fp16 add (alternating acc/tmp like the layer) */
            uint8_t *vtcm_c_tmp = vtcm_c_hmx + 4096u;
            for (size_t i = 0; i < total_tiles; i++) {
                if (i + 1 < total_tiles)
                    Q6_l2fetch_AP((void *)(B + (i + 1) * 16384u),
                                  ((2560ULL << 32) | (2560ULL << 16) | 8ULL) & 0xFFFFFFFFFFFFULL);
                hvx_dequant_q2_tile_to_vtcm_scaled_vec(vtcm_b, B + i * 16384u);
                uint8_t *deint_dst = (i & 3u) ? vtcm_c_tmp : vtcm_c_hmx;
                hmx_mit_mpy_32x32(vtcm_x_tiles, vtcm_b,         vtcm_c_hmx,         16u);
                hmx_mit_mpy_32x32(vtcm_x_tiles, vtcm_b + 32768u, vtcm_c_hmx + 2048u, 16u);
                hmx_mit_deinterleave_32x64(deint_dst, vtcm_c_hmx, vtcm_c_hmx + 2048u);
                hvx_add_fp16_32x64(vtcm_c_tmp, deint_dst);
            }
            sink += vtcm_c_tmp[0];
        } else if (op == 20) {
            /* dequant all tiles (vec2: vmpy_hf + tree shifts) with prefetch */
            for (size_t i = 0; i < total_tiles; i++) {
                if (i + 1 < total_tiles)
                    Q6_l2fetch_AP((void *)(B + (i + 1) * 16384u),
                                  ((2560ULL << 32) | (2560ULL << 16) | 8ULL) & 0xFFFFFFFFFFFFULL);
                hvx_dequant_q2_tile_to_vtcm_scaled_vec2(vtcm_b, B + i * 16384u);
            }
            sink += vtcm_b[0];
        } else if (op == 21) {
            /* full per-tile body with the vec2 dequant */
            uint8_t *vtcm_c_tmp = vtcm_c_hmx + 4096u;
            for (size_t i = 0; i < total_tiles; i++) {
                if (i + 1 < total_tiles)
                    Q6_l2fetch_AP((void *)(B + (i + 1) * 16384u),
                                  ((2560ULL << 32) | (2560ULL << 16) | 8ULL) & 0xFFFFFFFFFFFFULL);
                hvx_dequant_q2_tile_to_vtcm_scaled_vec2(vtcm_b, B + i * 16384u);
                uint8_t *deint_dst = (i & 3u) ? vtcm_c_tmp : vtcm_c_hmx;
                hmx_mit_mpy_32x32(vtcm_x_tiles, vtcm_b,         vtcm_c_hmx,         16u);
                hmx_mit_mpy_32x32(vtcm_x_tiles, vtcm_b + 32768u, vtcm_c_hmx + 2048u, 16u);
                hmx_mit_deinterleave_32x64(deint_dst, vtcm_c_hmx, vtcm_c_hmx + 2048u);
                hvx_add_fp16_32x64(vtcm_c_tmp, deint_dst);
            }
            sink += vtcm_c_tmp[0];
        } else if (op == 22) {
            /* vec2 dequant, no prefetch */
            for (size_t i = 0; i < total_tiles; i++)
                hvx_dequant_q2_tile_to_vtcm_scaled_vec2(vtcm_b, B + i * 16384u);
            sink += vtcm_b[0];
        } else if (op == 17) {
            /* epilogue part A: silu(g)*u scalar over 8 x mi (512) */
            uint8_t *vb = g_vtcm;
            __fp16 *g_out = (__fp16 *)(vb + 0);
            __fp16 *u_out = (__fp16 *)(vb + 4096);
            __fp16 *act_out = (__fp16 *)(vb + 8192);
            for (int e = 0; e < 8; e++)
                moe_silu_mul_vtcm(act_out, g_out, u_out, (uint32_t)mi);
            sink += (uint32_t)act_out[0];
        } else if (op == 18) {
            /* epilogue part B: weighted sum out_f += w*y (8 x K) */
            uint8_t *vb = g_vtcm;
            __fp16 *y_out = (__fp16 *)(vb + 16384);
            float *out_f = (float *)(vb + 65536);
            for (int e = 0; e < 8; e++)
                moe_wsum_vtcm(out_f, y_out, 0.5f, (uint32_t)K);
            sink += (uint32_t)out_f[0];
        } else if (op == 19) {
            /* epilogue part C: pack act (mi -> 32x512 tile) x8 */
            uint8_t *vb = g_vtcm;
            __fp16 *act_out = (__fp16 *)(vb + 8192);
            for (int e = 0; e < 8; e++)
                moe_pack_act_m1(vtcm_x_tiles, vtcm_a_tmp, act_out, (uint32_t)mi);
            sink += vtcm_x_tiles[0];
        } else if (op == 15) {
            /* raw read of the compressed blob (10240-B tiles) */
            sink += hvx_sum_blob(B, total_tiles * 10240u);
        } else if (op == 16) {
            /* fp8 dequant only, with prefetch (no hmx) */
            for (size_t i = 0; i < total_tiles; i++) {
                if (i + 1 < total_tiles)
                    Q6_l2fetch_AP((void *)(B + (i + 1) * 10240u),
                                  ((2560ULL << 32) | (2560ULL << 16) | 8ULL) & 0xFFFFFFFFFFFFULL);
                hvx_dequant_q2f8_tile_to_vtcm_vec(vtcm_b, B + i * 10240u);
            }
            sink += vtcm_b[0];
        } else if (op == 14) {
            /* prefetch only (no dequant): measures whether l2fetch itself costs */
            for (size_t i = 0; i < total_tiles; i++) {
                if (i + 1 < total_tiles)
                    Q6_l2fetch_AP((void *)(B + (i + 1) * 16384u),
                                  ((2560ULL << 32) | (2560ULL << 16) | 8ULL) & 0xFFFFFFFFFFFFULL);
            }
            sink += 1;
        } else if (op == 10) {
            /* pure call overhead: nothing */
            sink += 1;
        } else if (op == 11) {
            /* fp8 compressed: full per-tile body (dequant fp8 + mpy + deint + add) */
            uint8_t *vtcm_c_tmp = vtcm_c_hmx + 4096u;
            for (size_t i = 0; i < total_tiles; i++) {
                if (i + 1 < total_tiles)
                    Q6_l2fetch_AP((void *)(B + (i + 1) * 10240u),
                                  ((2560ULL << 32) | (2560ULL << 16) | 8ULL) & 0xFFFFFFFFFFFFULL);
                hvx_dequant_q2f8_tile_to_vtcm_vec(vtcm_b, B + i * 10240u);
                uint8_t *deint_dst = (i & 3u) ? vtcm_c_tmp : vtcm_c_hmx;
                hmx_mit_mpy_32x32(vtcm_x_tiles, vtcm_b,         vtcm_c_hmx,         16u);
                hmx_mit_mpy_32x32(vtcm_x_tiles, vtcm_b + 32768u, vtcm_c_hmx + 2048u, 16u);
                hmx_mit_deinterleave_32x64(deint_dst, vtcm_c_hmx, vtcm_c_hmx + 2048u);
                hvx_add_fp16_32x64(vtcm_c_tmp, deint_dst);
            }
            sink += vtcm_c_tmp[0];
        } else if (op == 12) {
            /* epilogue only: 8 experts x (silu 512 + pack act 512 + weighted
             * sum 2048) + final fp16 conversion of K, as in the layer */
            uint8_t *vb = g_vtcm;
            __fp16 *g_out = (__fp16 *)(vb + 0);
            __fp16 *u_out = (__fp16 *)(vb + 4096);
            __fp16 *act_out = (__fp16 *)(vb + 8192);
            __fp16 *y_out = (__fp16 *)(vb + 16384);
            float *out_f = (float *)(vb + 65536);
            for (int e = 0; e < 8; e++) {
                moe_silu_mul_vtcm(act_out, g_out, u_out, (uint32_t)mi);
                moe_pack_act_m1(vtcm_x_tiles, vtcm_a_tmp, act_out, (uint32_t)mi);
                moe_wsum_vtcm(out_f, y_out, 0.5f, (uint32_t)K);
            }
            sink += (uint32_t)out_f[0];
        } else if (op == 13) {
            /* final fp16 conversion of K floats */
            float *out_f = (float *)g_vtcm;
            __fp16 hb[64] __attribute__((aligned(128)));
            for (uint32_t i = 0; i < (uint32_t)K; i += 64u) {
                HVX_Vector a0 = *(const HVX_Vector *)(out_f + i);
                HVX_Vector a1 = *(const HVX_Vector *)(out_f + i + 32);
                *(HVX_Vector *)hb = Q6_Vhf_vcvt_VsfVsf(a0, a1);
                sink += (uint32_t)hb[0];
            }
        }
    }
    if (out_sum && out_sumLen > 0) out_sum[0] = (int)sink;

    if (locked) {
        if (g_lkind == LOCK_4) {
            if (hmx_busy) *hmx_busy = 0U;
            HAP_compute_res_hmx_unlock4(g_ctx_id, hmx_busy);
        } else if (g_lkind == LOCK_3) {
            if (hmx_mutex.unlock) hmx_mutex.unlock(hmx_mutex.mutex);
            HAP_compute_res_hmx_unlock3(g_ctx_id, HAP_COMPUTE_RES_HMX_NON_SHARED, &hmx_mutex);
        } else {
            HAP_compute_res_hmx_unlock(g_ctx_id);
        }
    }
    return rc;
}