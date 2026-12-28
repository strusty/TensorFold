#include <stdint.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include "AEEStdDef.h"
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
static void hvx_dequant_q2_tile_to_vtcm_scaled_vec(uint8_t *vtcm_b, const uint8_t *src_q2s) {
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
                HVX_Vector r = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(idx, sc));
                dst_h[8u * g + (7u - k)] = r;
                HVX_Vector t2 = Q6_Vh_vadd_VhVh(t, t);
                t = Q6_Vh_vadd_VhVh(t2, t2);
            }
        }
    }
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

/* M=1 GEMM: C[1 x N] = gs * (A_tiles @ dequant_q2s(B)) using HMX. */
static void moe_gemm_m1(
    const uint8_t *a_tiles, const uint8_t *b, uint32_t n_ntiles, uint32_t n_ktiles,
    uint8_t *vtcm_b, uint8_t *vtcm_c_hmx, uint8_t *vtcm_c_tmp, uint8_t *vtcm_acc,
    __fp16 *c_out, uint32_t N, float gs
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
                const uint8_t *next_b = b + (bt_idx + 1) * 16384u;
                Q6_l2fetch_AP((void *)next_b, ((2560ULL << 32) | (2560ULL << 16) | 8ULL) & 0xFFFFFFFFFFFFULL);
            }
            hvx_dequant_q2_tile_to_vtcm_scaled_vec(vtcm_b, b + bt_idx * 16384u);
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

int hmx_prefill_moe_layer_q2s(
    const unsigned short *A_fp16, int A_fp16Len,
    const unsigned char *B_q2s, int B_q2sLen,
    const float *gs, int gsLen,
    const float *weights, int weightsLen,
    int K, int mi,
    unsigned short *OUT_fp16, int OUT_fp16Len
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
    size_t gate_bytes = (size_t)n_ntiles_g * n_ktiles * 16384u;
    size_t down_bytes = (size_t)n_ntiles_d * n_ktiles_d * 16384u;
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
                    vtcm_b, vtcm_c_hmx, vtcm_c_tmp, vtcm_acc, g_out, (uint32_t)mi, gs_g);
        moe_gemm_m1(vtcm_x_tiles, bu, n_ntiles_g, n_ktiles,
                    vtcm_b, vtcm_c_hmx, vtcm_c_tmp, vtcm_acc, u_out, (uint32_t)mi, gs_u);

        {
            __fp16 gb[64] __attribute__((aligned(128))), ub[64] __attribute__((aligned(128))), ab[64] __attribute__((aligned(128)));
            for (uint32_t i = 0; i < (uint32_t)mi; i += 64u) {
                hvx_load_bytes(gb, g_out + i, 128);
                hvx_load_bytes(ub, u_out + i, 128);
                for (int j = 0; j < 64; j++) {
                    float gf = (float)gb[j];
                    float uf = (float)ub[j];
                    ab[j] = (__fp16)((gf / (1.0f + moe_exp(-gf))) * uf);
                }
                hvx_store_bytes(act_out + i, ab, 128);
            }
        }

        moe_pack_act_m1(vtcm_act_tile, vtcm_a_tmp, act_out, (uint32_t)mi);

        moe_gemm_m1(vtcm_act_tile, bd, n_ntiles_d, n_ktiles_d,
                    vtcm_b, vtcm_c_hmx, vtcm_c_tmp, vtcm_acc, y_out, (uint32_t)K, gs_d);

        {
            __fp16 yb[64] __attribute__((aligned(128)));
            float ob[64] __attribute__((aligned(128)));
            for (uint32_t i = 0; i < (uint32_t)K; i += 64u) {
                hvx_load_bytes(yb, y_out + i, 128);
                hvx_load_bytes(ob, out_f + i, 256);
                for (int j = 0; j < 64; j++) ob[j] += w * (float)yb[j];
                hvx_store_bytes(out_f + i, ob, 256);
            }
        }
    }

    {
        __fp16 *out_h = (__fp16 *)OUT_fp16;
        float ob[64] __attribute__((aligned(128)));
        __fp16 hb[64] __attribute__((aligned(128)));
        for (uint32_t i = 0; i < (uint32_t)K; i += 64u) {
            hvx_load_bytes(ob, out_f + i, 256);
            for (int j = 0; j < 64; j++) hb[j] = (__fp16)ob[j];
            for (int j = 0; j < 64; j++) out_h[i + j] = hb[j];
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
