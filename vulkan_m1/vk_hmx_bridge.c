#include "vk_hmx_bridge.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

size_t tf_hmx_q4_bytes(uint32_t n_out, uint32_t k_in) {
    if ((n_out & 63u) != 0 || (k_in % 512u) != 0) return 0;
    return (size_t)(n_out / 64u) * (size_t)(k_in / 512u) * 20480u;
}

size_t tf_hmx_q2_bytes(uint32_t n_out, uint32_t k_in) {
    if ((n_out & 63u) != 0 || (k_in % 512u) != 0) return 0;
    return (size_t)(n_out / 64u) * (size_t)(k_in / 512u) * 8192u;
}

size_t tf_hmx_q2s_bytes(uint32_t n_out, uint32_t k_in) {
    if ((n_out & 63u) != 0 || (k_in % 512u) != 0) return 0;
    return (size_t)(n_out / 64u) * (size_t)(k_in / 512u) * 16384u;
}

/* fp8-scale compressed tile: 8192 B weights + 2048 B fp8 E4M3 scales. */
size_t tf_hmx_q2f8_bytes(uint32_t n_out, uint32_t k_in) {
    if ((n_out & 63u) != 0 || (k_in % 512u) != 0) return 0;
    return (size_t)(n_out / 64u) * (size_t)(k_in / 512u) * 10240u;
}

static inline uint16_t tf_fp8_e4m3_to_fp16(uint8_t c) {
    uint32_t e = ((uint32_t)c >> 3) & 15u;
    uint32_t m = (uint32_t)c & 7u;
    uint32_t sign = ((uint32_t)c & 128u) << 24;
    uint32_t bits;
    if (e == 15u && m == 7u) {
        bits = 0x7fc00000u;
    } else if (e == 0u) {
        float f = (float)m * (1.0f / 512.0f);
        uint32_t fb;
        memcpy(&fb, &f, 4);
        bits = fb | sign;
    } else {
        bits = sign | ((e + 120u) << 23) | (m << 20);
    }
    float fv;
    memcpy(&fv, &bits, 4);
    __fp16 h = (__fp16)fv;
    uint16_t r;
    memcpy(&r, &h, 2);
    return r;
}

#ifndef __ANDROID__

int tf_hmx_init(void) { return -1; }
int tf_hmx_ready(void) { return 0; }
void tf_hmx_shutdown(void) {}
void *tf_hmx_pack_q4_from_vk(const uint8_t *w, const uint16_t *s, const uint16_t *b, uint32_t n, uint32_t k) {
    (void)w; (void)s; (void)b; (void)n; (void)k;
    return NULL;
}
void *tf_hmx_pack_q2_from_vk(const uint8_t *w, uint32_t n, uint32_t k) {
    (void)w; (void)n; (void)k;
    return NULL;
}
void *tf_hmx_pack_q2s_from_vk(const uint8_t *w, const uint8_t *s, uint32_t n, uint32_t k) {
    (void)w; (void)s; (void)n; (void)k;
    return NULL;
}
int tf_hmx_gemm_q2_bf16(const uint16_t *a, uint32_t as, const void *b, uint16_t *c, uint32_t cs, uint32_t co, uint32_t m, uint32_t k, uint32_t n) {
    (void)a; (void)as; (void)b; (void)c; (void)cs; (void)co; (void)m; (void)k; (void)n;
    return -1;
}

int tf_hmx_gemm_q2s_bf16(const uint16_t *a, uint32_t as, const void *b, uint16_t *c, uint32_t cs, uint32_t co, uint32_t m, uint32_t k, uint32_t n, float gs) {
    (void)a; (void)as; (void)b; (void)c; (void)cs; (void)co; (void)m; (void)k; (void)n; (void)gs;
    return -1;
}
size_t tf_hmx_moe_layer_q2s_bytes(uint32_t K, uint32_t mi) { (void)K; (void)mi; return 0; }
void *tf_hmx_pack_moe_layer_q2s(const uint8_t *w, const uint8_t *s, uint32_t K, uint32_t mi) { (void)w; (void)s; (void)K; (void)mi; return NULL; }
int tf_hmx_moe_layer_bf16(const uint16_t *a, const void *b, const float *gs, const float *w, uint16_t *o, uint32_t K, uint32_t mi) {
    (void)a; (void)b; (void)gs; (void)w; (void)o; (void)K; (void)mi;
    return -1;
}
void tf_hmx_free_weight(void *p) { (void)p; }
int tf_hmx_gemm_q4_bf16(const uint16_t *a, uint32_t as, const void *b, uint16_t *c, uint32_t cs, uint32_t co, uint32_t m, uint32_t k, uint32_t n) {
    (void)a; (void)as; (void)b; (void)c; (void)cs; (void)co; (void)m; (void)k; (void)n;
    return -1;
}

#else

#include <dlfcn.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

typedef uint32_t remote_handle;
typedef struct {
    void *pv;
    size_t nLen;
} remote_buf;
typedef union {
    remote_buf buf;
    uint32_t h;
} remote_arg;

struct remote_rpc_control_unsigned_module {
    int domain;
    int enable;
};

#define CDSP_DOMAIN_ID 3
#define DSPRPC_CONTROL_UNSIGNED_MODULE 3
#define RPCMEM_HEAP_ID_SYSTEM 25
#define RPCMEM_DEFAULT_FLAGS 1

#define REMOTE_SCALARS_MAKEX(attr, method, in, out, oin, oout) \
    ((((uint32_t)(attr)   & 0xFu)  << 28) | \
     (((uint32_t)(method) & 0xFu)  << 24) | \
     (((uint32_t)(in)     & 0xFFu) << 16) | \
     (((uint32_t)(out)    & 0xFFu) << 8)  | \
     (((uint32_t)(oin)    & 0xFu)  << 4)  | \
     (((uint32_t)(oout)   & 0xFu)))

typedef int (*fn_remote_session_control)(uint32_t req, void *data, uint32_t datalen);
typedef int (*fn_remote_handle_open)(const char *name, remote_handle *ph);
typedef int (*fn_remote_handle_invoke)(remote_handle h, uint32_t sc, remote_arg *pra);
typedef int (*fn_remote_handle_close)(remote_handle h);
typedef void (*fn_rpcmem_init)(void);
typedef void (*fn_rpcmem_deinit)(void);
typedef void *(*fn_rpcmem_alloc)(int heapid, uint32_t flags, int size);
typedef void (*fn_rpcmem_free)(void *po);

static void *g_dl = NULL;
static fn_remote_session_control p_session_control = NULL;
static fn_remote_handle_open p_handle_open = NULL;
static fn_remote_handle_invoke p_handle_invoke = NULL;
static fn_remote_handle_close p_handle_close = NULL;
static fn_rpcmem_init p_rpcmem_init = NULL;
static fn_rpcmem_deinit p_rpcmem_deinit = NULL;
static fn_rpcmem_alloc p_rpcmem_alloc = NULL;
static fn_rpcmem_free p_rpcmem_free = NULL;

static remote_handle g_h = (remote_handle)-1;
static int g_ready = 0;

/* Persistent ION scratch buffers for A_fp16 (max 128*4096*2 = 1 MB) and C_fp16 (max 128*8192*2 = 2 MB) */
static uint16_t *g_a_buf = NULL;
static size_t g_a_cap = 0;
static uint16_t *g_c_buf = NULL;
static size_t g_c_cap = 0;

static inline uint16_t bf16_to_fp16(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    __fp16 h = (__fp16)f;
    uint16_t r;
    memcpy(&r, &h, 2);
    return r;
}

static inline uint16_t fp16_to_bf16(uint16_t hbits) {
    __fp16 h;
    memcpy(&h, &hbits, 2);
    float f = (float)h;
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static int tf_hmx_open_handle(uint32_t *lock_api_out) {
    if (!p_session_control || !p_handle_open || !p_handle_invoke || !p_handle_close) return -2;

    struct remote_rpc_control_unsigned_module req;
    req.domain = CDSP_DOMAIN_ID;
    req.enable = 1;
    (void)p_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &req, sizeof(req));

    int rc = p_handle_open("file:///libhmx_prefill_skel.so?hmx_prefill_skel_handle_invoke&_modver=1.0&_dom=cdsp", &g_h);
    if (rc != 0) {
        rc = p_handle_open("hmx_prefill", &g_h);
    }
    if (rc != 0 || g_h == (remote_handle)-1) {
        fprintf(stderr, "VK_HMX: remote_handle_open(hmx_prefill) failed rc=0x%x\n", rc);
        g_h = (remote_handle)-1;
        return -3;
    }

    /* Call method 0: open_session(&lock_api) */
    uint32_t lock_api = 0;
    remote_arg pra[1];
    memset(pra, 0, sizeof(pra));
    pra[0].buf.pv = &lock_api;
    pra[0].buf.nLen = sizeof(lock_api);
    rc = p_handle_invoke(g_h, REMOTE_SCALARS_MAKEX(0, 0, 0, 1, 0, 0), pra);
    if (rc != 0) {
        fprintf(stderr, "VK_HMX: open_session failed rc=0x%x\n", rc);
        p_handle_close(g_h);
        g_h = (remote_handle)-1;
        return -4;
    }
    if (lock_api_out) *lock_api_out = lock_api;
    return 0;
}

/* Reconnect only the FastRPC CDSP session handle, keeping ION/rpcmem weight and scratch buffers intact. */
static int tf_hmx_reconnect(void) {
    if (!g_dl || !g_a_buf || !g_c_buf) return -1;
    if (g_h != (remote_handle)-1 && p_handle_close) {
        (void)p_handle_close(g_h);
        g_h = (remote_handle)-1;
    }
    g_ready = 0;
    uint32_t lock_api = 0;
    int rc = tf_hmx_open_handle(&lock_api);
    if (rc != 0) return rc;
    g_ready = 1;
    fprintf(stderr, "VK_HMX_RECONNECT_OK lock_api=%u\n", lock_api);
    return 0;
}

int tf_hmx_init(void) {
    if (g_ready) return 0;

    g_dl = dlopen("libcdsprpc.so", RTLD_NOW);
    if (!g_dl) g_dl = dlopen("/vendor/lib64/libcdsprpc.so", RTLD_NOW);
    if (!g_dl) {
        fprintf(stderr, "VK_HMX: dlopen(libcdsprpc.so) failed: %s\n", dlerror());
        return -1;
    }

    p_session_control = (fn_remote_session_control)dlsym(g_dl, "remote_session_control");
    p_handle_open     = (fn_remote_handle_open)dlsym(g_dl, "remote_handle_open");
    p_handle_invoke   = (fn_remote_handle_invoke)dlsym(g_dl, "remote_handle_invoke");
    p_handle_close    = (fn_remote_handle_close)dlsym(g_dl, "remote_handle_close");
    p_rpcmem_init     = (fn_rpcmem_init)dlsym(g_dl, "rpcmem_init");
    p_rpcmem_deinit   = (fn_rpcmem_deinit)dlsym(g_dl, "rpcmem_deinit");
    p_rpcmem_alloc    = (fn_rpcmem_alloc)dlsym(g_dl, "rpcmem_alloc");
    p_rpcmem_free     = (fn_rpcmem_free)dlsym(g_dl, "rpcmem_free");

    if (!p_session_control || !p_handle_open || !p_handle_invoke || !p_handle_close ||
        !p_rpcmem_init || !p_rpcmem_alloc || !p_rpcmem_free) {
        fprintf(stderr, "VK_HMX: missing FastRPC symbols in libcdsprpc.so\n");
        return -2;
    }

    p_rpcmem_init();

    uint32_t lock_api = 0;
    int rc = tf_hmx_open_handle(&lock_api);
    if (rc != 0) return rc;

    g_a_cap = 128u * 4096u;
    g_c_cap = 128u * 8192u;
    g_a_buf = (uint16_t *)p_rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)(g_a_cap * 2u));
    g_c_buf = (uint16_t *)p_rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)(g_c_cap * 2u));
    if (!g_a_buf || !g_c_buf) {
        fprintf(stderr, "VK_HMX: rpcmem_alloc scratch failed\n");
        tf_hmx_shutdown();
        return -5;
    }

    g_ready = 1;
    fprintf(stderr, "VK_HMX_READY lock_api=%u (Hexagon v81 CDSP Q4->FP16 HMX active)\n", lock_api);
    return 0;
}

int tf_hmx_ready(void) { return g_ready; }

void tf_hmx_shutdown(void) {
    if (g_h != (remote_handle)-1 && p_handle_invoke && p_handle_close) {
        (void)p_handle_invoke(g_h, REMOTE_SCALARS_MAKEX(0, 2, 0, 0, 0, 0), NULL);
        p_handle_close(g_h);
        g_h = (remote_handle)-1;
    }
    if (g_a_buf && p_rpcmem_free) { p_rpcmem_free(g_a_buf); g_a_buf = NULL; }
    if (g_c_buf && p_rpcmem_free) { p_rpcmem_free(g_c_buf); g_c_buf = NULL; }
    g_a_cap = g_c_cap = 0;
    g_ready = 0;
}

void *tf_hmx_pack_q4_from_vk(
    const uint8_t *w_q4,
    const uint16_t *sc_bf16,
    const uint16_t *bi_bf16,
    uint32_t n_out,
    uint32_t k_in
) {
    if (!g_ready || !p_rpcmem_alloc) return NULL;
    size_t total = tf_hmx_q4_bytes(n_out, k_in);
    if (total == 0) return NULL;

    uint8_t *dst_base = (uint8_t *)p_rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)total);
    if (!dst_base) return NULL;

    uint32_t n_ntiles = n_out / 64u;
    uint32_t n_ktiles = k_in / 512u;
    uint32_t gpr = k_in / 64u;
    uint32_t k_half = k_in / 2u;
    uint8_t *out = dst_base;

    for (uint32_t ni = 0; ni < n_ntiles; ni++) {
        uint32_t n0 = ni * 64u;
        for (uint32_t kti = 0; kti < n_ktiles; kti++) {
            uint32_t k0 = kti * 512u;
            for (uint32_t h = 0; h < 2u; h++) {
                uint32_t col_base = n0 + h * 32u;
                for (uint32_t g = 0; g < 8u; g++) {
                    uint32_t kg0 = k0 + g * 64u;
                    uint32_t g_idx = kti * 8u + g;
                    uint16_t sc_vec[64];
                    uint16_t bi_vec[64];
                    uint8_t q_blk[64][32];

                    for (uint32_t c = 0; c < 32u; c++) {
                        uint32_t row_n = col_base + c;
                        uint16_t sc_h = bf16_to_fp16(sc_bf16[(size_t)row_n * gpr + g_idx]);
                        uint16_t bi_h = bf16_to_fp16(bi_bf16[(size_t)row_n * gpr + g_idx]);
                        sc_vec[2u * c]     = sc_h;
                        sc_vec[2u * c + 1] = sc_h;
                        bi_vec[2u * c]     = bi_h;
                        bi_vec[2u * c + 1] = bi_h;

                        const uint8_t *w_row = w_q4 + (size_t)row_n * k_half + (kg0 / 2u);
                        for (uint32_t r = 0; r < 64u; r += 2u) {
                            uint8_t packed = w_row[r >> 1];
                            q_blk[r][c]     = packed & 0x0Fu;
                            q_blk[r + 1][c] = (packed >> 4) & 0x0Fu;
                        }
                    }

                    memcpy(out, sc_vec, 128); out += 128;
                    memcpy(out, bi_vec, 128); out += 128;

                    for (uint32_t q = 0; q < 8u; q++) {
                        uint32_t v0 = q * 4u;
                        uint8_t vec[128];
                        for (uint32_t c = 0; c < 32u; c++) {
                            uint8_t e0_e = q_blk[2u * (v0 + 0u) + 0u][c];
                            uint8_t e0_o = q_blk[2u * (v0 + 0u) + 1u][c];
                            uint8_t e2_e = q_blk[2u * (v0 + 2u) + 0u][c];
                            uint8_t e2_o = q_blk[2u * (v0 + 2u) + 1u][c];
                            vec[2u * c + 0u] = (uint8_t)(e0_e | (e2_e << 4));
                            vec[2u * c + 1u] = (uint8_t)(e0_o | (e2_o << 4));

                            uint8_t e1_e = q_blk[2u * (v0 + 1u) + 0u][c];
                            uint8_t e1_o = q_blk[2u * (v0 + 1u) + 1u][c];
                            uint8_t e3_e = q_blk[2u * (v0 + 3u) + 0u][c];
                            uint8_t e3_o = q_blk[2u * (v0 + 3u) + 1u][c];
                            vec[64u + 2u * c + 0u] = (uint8_t)(e1_e | (e3_e << 4));
                            vec[64u + 2u * c + 1u] = (uint8_t)(e1_o | (e3_o << 4));
                        }
                        memcpy(out, vec, 128); out += 128;
                    }
                }
            }
        }
    }
    return dst_base;
}

void tf_hmx_free_weight(void *ptr) {
    if (ptr && p_rpcmem_free) p_rpcmem_free(ptr);
}

static void convert_bf16_to_fp16_row(uint16_t *dst, const uint16_t *src, uint32_t n) {
    uint32_t i = 0;
#if defined(__aarch64__)
    for (; i + 8u <= n; i += 8u) {
        uint16x8_t b = vld1q_u16(src + i);
        uint32x4_t lo32 = vshll_n_u16(vget_low_u16(b), 16);
        uint32x4_t hi32 = vshll_n_u16(vget_high_u16(b), 16);
        float16x4_t lo16 = vcvt_f16_f32(vreinterpretq_f32_u32(lo32));
        float16x4_t hi16 = vcvt_f16_f32(vreinterpretq_f32_u32(hi32));
        vst1q_u16(dst + i, vreinterpretq_u16_f16(vcombine_f16(lo16, hi16)));
    }
#endif
    for (; i < n; i++) dst[i] = bf16_to_fp16(src[i]);
}

static void convert_fp16_to_bf16_row(uint16_t *dst, const uint16_t *src, uint32_t n) {
    uint32_t i = 0;
#if defined(__aarch64__)
    const uint32x4_t c_7fff = vdupq_n_u32(0x7FFFu);
    const uint32x4_t c_1 = vdupq_n_u32(1u);
    for (; i + 8u <= n; i += 8u) {
        float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(src + i));
        uint32x4_t u0 = vreinterpretq_u32_f32(vcvt_f32_f16(vget_low_f16(h)));
        uint32x4_t u1 = vreinterpretq_u32_f32(vcvt_f32_f16(vget_high_f16(h)));
        u0 = vaddq_u32(u0, vaddq_u32(c_7fff, vandq_u32(vshrq_n_u32(u0, 16), c_1)));
        u1 = vaddq_u32(u1, vaddq_u32(c_7fff, vandq_u32(vshrq_n_u32(u1, 16), c_1)));
        uint16x4_t b0 = vshrn_n_u32(u0, 16);
        uint16x4_t b1 = vshrn_n_u32(u1, 16);
        vst1q_u16(dst + i, vcombine_u16(b0, b1));
    }
#endif
    for (; i < n; i++) dst[i] = fp16_to_bf16(src[i]);
}

int tf_hmx_gemm_q4_bf16(
    const uint16_t *A_bf16,
    uint32_t a_row_stride_elems,
    const void *B_q4_rpcmem,
    uint16_t *C_bf16,
    uint32_t c_row_stride_elems,
    uint32_t c_col_offset,
    uint32_t M,
    uint32_t K,
    uint32_t N
) {
    if (!B_q4_rpcmem) return -1;
    if (!g_ready) {
        if (tf_hmx_reconnect() != 0) return -1;
    }
    if (M > 128u) {
        /* The DSP scratch holds 128 rows: a longer chunk runs as 128-row blocks against the same weights. */
        for (uint32_t r0 = 0; r0 < M; r0 += 128u) {
            uint32_t m = (M - r0 < 128u) ? (M - r0) : 128u;
            int rc = tf_hmx_gemm_q4_bf16(A_bf16 + (size_t)r0 * a_row_stride_elems, a_row_stride_elems, B_q4_rpcmem,
                                         C_bf16 + (size_t)r0 * c_row_stride_elems, c_row_stride_elems, c_col_offset,
                                         m, K, N);
            if (rc != 0) return rc;
        }
        return 0;
    }
    if (M == 0 || (K % 512u) != 0 || (N & 63u) != 0) return -2;
    size_t a_len = (size_t)M * (size_t)K;
    size_t c_len = (size_t)M * (size_t)N;
    size_t q4_bytes = tf_hmx_q4_bytes(N, K);
    if (a_len > g_a_cap || c_len > g_c_cap || q4_bytes == 0) return -3;

    for (uint32_t r = 0; r < M; r++) {
        convert_bf16_to_fp16_row(g_a_buf + (size_t)r * K, A_bf16 + (size_t)r * a_row_stride_elems, K);
    }

    uint32_t primIn[6];
    primIn[0] = (uint32_t)a_len;
    primIn[1] = (uint32_t)q4_bytes;
    primIn[2] = (uint32_t)c_len;
    primIn[3] = M;
    primIn[4] = K;
    primIn[5] = N;

    remote_arg pra[4];
    memset(pra, 0, sizeof(pra));
    pra[0].buf.pv = primIn;
    pra[0].buf.nLen = sizeof(primIn);
    pra[1].buf.pv = g_a_buf;
    pra[1].buf.nLen = a_len * 2u;
    pra[2].buf.pv = (void *)B_q4_rpcmem;
    pra[2].buf.nLen = q4_bytes;
    pra[3].buf.pv = g_c_buf;
    pra[3].buf.nLen = c_len * 2u;

    int rc = p_handle_invoke(g_h, REMOTE_SCALARS_MAKEX(0, 1, 3, 1, 0, 0), pra);
    if (rc != 0) {
        fprintf(stderr, "VK_HMX_INVOKE_ERR rc=0x%x — attempting FastRPC reconnect\n", rc);
        if (tf_hmx_reconnect() == 0) {
            rc = p_handle_invoke(g_h, REMOTE_SCALARS_MAKEX(0, 1, 3, 1, 0, 0), pra);
        }
        if (rc != 0) {
            fprintf(stderr, "VK_HMX_INVOKE_FAIL_AFTER_RECONNECT rc=0x%x\n", rc);
            g_ready = 0;
            return rc;
        }
    }

    for (uint32_t r = 0; r < M; r++) {
        convert_fp16_to_bf16_row(C_bf16 + (size_t)r * c_row_stride_elems + c_col_offset, g_c_buf + (size_t)r * N, N);
    }
    return 0;
}

void *tf_hmx_pack_q2_from_vk(const uint8_t *w_q2, uint32_t n_out, uint32_t k_in) {
    if (!g_ready || !p_rpcmem_alloc) return NULL;
    size_t total = tf_hmx_q2_bytes(n_out, k_in);
    if (total == 0) return NULL;
    uint8_t *dst_base = (uint8_t *)p_rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)total);
    if (!dst_base) return NULL;

    uint32_t n_ntiles = n_out / 64u;
    uint32_t n_ktiles = k_in / 512u;
    size_t row_bytes = (size_t)k_in / 4u; /* k_in/16 uint32 words per row */
    uint8_t *out = dst_base;

    for (uint32_t ni = 0; ni < n_ntiles; ni++) {
        uint32_t n0 = ni * 64u;
        for (uint32_t kti = 0; kti < n_ktiles; kti++) {
            size_t k_off = (size_t)(kti * 512u / 16u) * 4u; /* 128-byte k-slice of 512 codes */
            for (uint32_t nl = 0; nl < 64u; nl++) {
                memcpy(out + (size_t)nl * 128u, w_q2 + (size_t)(n0 + nl) * row_bytes + k_off, 128u);
            }
            out += 8192u;
        }
    }
    return dst_base;
}

static uint8_t g_ev_tab[256], g_od_tab[256];
static uint16_t g_s_tab[256];
static int g_ev_ready = 0;
static void init_ev_tab(void) {
    for (uint32_t b = 0; b < 256u; b++) {
        uint8_t ev = 0, od = 0;
        for (uint32_t i = 0; i < 4u; i++) {
            uint32_t c = (b >> (2u * i)) & 3u;
            if (i & 1u) od |= (uint8_t)(c << (2u * (i >> 1)));
            else        ev |= (uint8_t)(c << (2u * (i >> 1)));
        }
        g_ev_tab[b] = ev; g_od_tab[b] = od;
        g_s_tab[b] = tf_fp8_e4m3_to_fp16((uint8_t)b);
    }
    g_ev_ready = 1;
}

/* Pack one matrix (n_out x k_in) from vk_engine's [row, k/16] uint32 q2 words and
 * [row, k/16] fp8 scales into 16384-B HMX tiles. The source is read sequentially
 * (one 32-row x 128-B weight block and 32-row x 32-B scale block per k-tile,
 * staged in L1), then each 128-byte (h,g) output row is written with one store
 * (ION memory is uncached, per-halfword stores are ~8x slower). */
static void pack_q2s_into(uint8_t *dst_base, const uint8_t *w_q2, const uint8_t *s_fp8, uint32_t n_out, uint32_t k_in) {
    uint32_t n_ntiles = n_out / 64u;
    uint32_t n_ktiles = k_in / 512u;
    size_t row_bytes = (size_t)k_in / 4u;
    size_t s_row_bytes = (size_t)k_in / 16u;
    if (!g_ev_ready) init_ev_tab();
    uint8_t *out = dst_base;
    uint8_t wblk[32 * 128] __attribute__((aligned(64)));
    uint8_t sblk[32 * 32] __attribute__((aligned(64)));

    for (uint32_t ni = 0; ni < n_ntiles; ni++) {
        uint32_t n0 = ni * 64u;
        for (uint32_t kti = 0; kti < n_ktiles; kti++) {
            uint16_t *wt = (uint16_t *)out;
            uint16_t *st = (uint16_t *)(out + 8192u);
            for (uint32_t h = 0; h < 2u; h++) {
                uint32_t r0 = n0 + h * 32u;
                for (uint32_t r = 0; r < 32u; r++) {
                    memcpy(wblk + r * 128u, w_q2 + (size_t)(r0 + r) * row_bytes + (size_t)kti * 128u, 128);
                    memcpy(sblk + r * 32u, s_fp8 + (size_t)(r0 + r) * s_row_bytes + (size_t)kti * 32u, 32);
                }
                for (uint32_t g = 0; g < 32u; g++) {
                    uint16_t wl[64], sl[64];
                    for (uint32_t n = 0; n < 32u; n++) {
                        const uint8_t *wp = wblk + n * 128u + 4u * g;
                        uint8_t b0 = wp[0], b1 = wp[1], b2 = wp[2], b3 = wp[3];
                        wl[2u * n] = (uint16_t)g_ev_tab[b0] | ((uint16_t)g_ev_tab[b1] << 4)
                                   | ((uint16_t)g_ev_tab[b2] << 8) | ((uint16_t)g_ev_tab[b3] << 12);
                        wl[2u * n + 1u] = (uint16_t)g_od_tab[b0] | ((uint16_t)g_od_tab[b1] << 4)
                                        | ((uint16_t)g_od_tab[b2] << 8) | ((uint16_t)g_od_tab[b3] << 12);
                        uint16_t s = g_s_tab[sblk[n * 32u + g]];
                        sl[2u * n] = s; sl[2u * n + 1u] = s;
                    }
                    memcpy(wt + (size_t)h * 2048u + (size_t)g * 64u, wl, 128);
                    memcpy(st + (size_t)h * 2048u + (size_t)g * 64u, sl, 128);
                }
            }
            out += 16384u;
        }
    }
}

void *tf_hmx_pack_q2s_from_vk(const uint8_t *w_q2, const uint8_t *s_fp8, uint32_t n_out, uint32_t k_in) {
    if (!g_ready || !p_rpcmem_alloc) return NULL;
    size_t total = tf_hmx_q2s_bytes(n_out, k_in);
    if (total == 0) return NULL;
    uint8_t *dst_base = (uint8_t *)p_rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)total);
    if (!dst_base) return NULL;
    pack_q2s_into(dst_base, w_q2, s_fp8, n_out, k_in);
    return dst_base;
}

int tf_hmx_gemm_q2_bf16(
    const uint16_t *A_bf16,
    uint32_t a_row_stride_elems,
    const void *B_q2_rpcmem,
    uint16_t *C_bf16,
    uint32_t c_row_stride_elems,
    uint32_t c_col_offset,
    uint32_t M,
    uint32_t K,
    uint32_t N
) {
    if (!B_q2_rpcmem) return -1;
    if (!g_ready) {
        if (tf_hmx_reconnect() != 0) return -1;
    }
    if (M > 128u) {
        for (uint32_t r0 = 0; r0 < M; r0 += 128u) {
            uint32_t m = (M - r0 < 128u) ? (M - r0) : 128u;
            int rc = tf_hmx_gemm_q2_bf16(A_bf16 + (size_t)r0 * a_row_stride_elems, a_row_stride_elems, B_q2_rpcmem,
                                         C_bf16 + (size_t)r0 * c_row_stride_elems, c_row_stride_elems, c_col_offset,
                                         m, K, N);
            if (rc != 0) return rc;
        }
        return 0;
    }
    if (M == 0 || (K % 512u) != 0 || (N & 63u) != 0) return -2;
    size_t a_len = (size_t)M * (size_t)K;
    size_t c_len = (size_t)M * (size_t)N;
    size_t q2_bytes = tf_hmx_q2_bytes(N, K);
    if (a_len > g_a_cap || c_len > g_c_cap || q2_bytes == 0) return -3;

    for (uint32_t r = 0; r < M; r++) {
        convert_bf16_to_fp16_row(g_a_buf + (size_t)r * K, A_bf16 + (size_t)r * a_row_stride_elems, K);
    }

    uint32_t primIn[6];
    primIn[0] = (uint32_t)a_len;
    primIn[1] = (uint32_t)q2_bytes;
    primIn[2] = (uint32_t)c_len;
    primIn[3] = M;
    primIn[4] = K;
    primIn[5] = N;

    remote_arg pra[4];
    memset(pra, 0, sizeof(pra));
    pra[0].buf.pv = primIn;
    pra[0].buf.nLen = sizeof(primIn);
    pra[1].buf.pv = g_a_buf;
    pra[1].buf.nLen = a_len * 2u;
    pra[2].buf.pv = (void *)B_q2_rpcmem;
    pra[2].buf.nLen = q2_bytes;
    pra[3].buf.pv = g_c_buf;
    pra[3].buf.nLen = c_len * 2u;

    /* method 3: open_session=0, gemm_q4=1, close_session=2, gemm_q2=3 */
    int rc = p_handle_invoke(g_h, REMOTE_SCALARS_MAKEX(0, 3, 3, 1, 0, 0), pra);
    if (rc != 0) {
        fprintf(stderr, "VK_HMX_Q2_INVOKE_ERR rc=0x%x - attempting FastRPC reconnect\n", rc);
        if (tf_hmx_reconnect() == 0) {
            rc = p_handle_invoke(g_h, REMOTE_SCALARS_MAKEX(0, 3, 3, 1, 0, 0), pra);
        }
        if (rc != 0) {
            fprintf(stderr, "VK_HMX_Q2_INVOKE_FAIL_AFTER_RECONNECT rc=0x%x\n", rc);
            g_ready = 0;
            return rc;
        }
    }

    for (uint32_t r = 0; r < M; r++) {
        convert_fp16_to_bf16_row(C_bf16 + (size_t)r * c_row_stride_elems + c_col_offset, g_c_buf + (size_t)r * N, N);
    }
    return 0;
}


int tf_hmx_gemm_q2s_bf16(
    const uint16_t *A_bf16,
    uint32_t a_row_stride_elems,
    const void *B_q2_rpcmem,
    uint16_t *C_bf16,
    uint32_t c_row_stride_elems,
    uint32_t c_col_offset,
    uint32_t M,
    uint32_t K,
    uint32_t N,
    float gs
) {
    if (!B_q2_rpcmem) return -1;
    if (!g_ready) {
        if (tf_hmx_reconnect() != 0) return -1;
    }
    if (M > 128u) {
        for (uint32_t r0 = 0; r0 < M; r0 += 128u) {
            uint32_t m = (M - r0 < 128u) ? (M - r0) : 128u;
            int rc = tf_hmx_gemm_q2s_bf16(A_bf16 + (size_t)r0 * a_row_stride_elems, a_row_stride_elems, B_q2_rpcmem,
                                          C_bf16 + (size_t)r0 * c_row_stride_elems, c_row_stride_elems, c_col_offset,
                                          m, K, N, gs);
            if (rc != 0) return rc;
        }
        return 0;
    }
    if (M == 0 || (K % 512u) != 0 || (N & 63u) != 0) return -2;
    size_t a_len = (size_t)M * (size_t)K;
    size_t c_len = (size_t)M * (size_t)N;
    size_t q2_bytes = tf_hmx_q2s_bytes(N, K);
    if (a_len > g_a_cap || c_len > g_c_cap || q2_bytes == 0) return -3;

    for (uint32_t r = 0; r < M; r++) {
        convert_bf16_to_fp16_row(g_a_buf + (size_t)r * K, A_bf16 + (size_t)r * a_row_stride_elems, K);
    }

    uint32_t primIn[7];
    primIn[0] = (uint32_t)a_len;
    primIn[1] = (uint32_t)q2_bytes;
    primIn[2] = (uint32_t)c_len;
    primIn[3] = M;
    primIn[4] = K;
    primIn[5] = N;
    memcpy(&primIn[6], &gs, 4);

    remote_arg pra[4];
    memset(pra, 0, sizeof(pra));
    pra[0].buf.pv = primIn;
    pra[0].buf.nLen = sizeof(primIn);
    pra[1].buf.pv = g_a_buf;
    pra[1].buf.nLen = a_len * 2u;
    pra[2].buf.pv = (void *)B_q2_rpcmem;
    pra[2].buf.nLen = q2_bytes;
    pra[3].buf.pv = g_c_buf;
    pra[3].buf.nLen = c_len * 2u;

    /* method 3: open_session=0, gemm_q4=1, close_session=2, gemm_q2=3 */
    int rc = p_handle_invoke(g_h, REMOTE_SCALARS_MAKEX(0, 4, 3, 1, 0, 0), pra);
    if (rc != 0) {
        fprintf(stderr, "VK_HMX_Q2S_INVOKE_ERR rc=0x%x - attempting FastRPC reconnect\n", rc);
        if (tf_hmx_reconnect() == 0) {
            rc = p_handle_invoke(g_h, REMOTE_SCALARS_MAKEX(0, 4, 3, 1, 0, 0), pra);
        }
        if (rc != 0) {
            fprintf(stderr, "VK_HMX_Q2S_INVOKE_FAIL_AFTER_RECONNECT rc=0x%x\n", rc);
            g_ready = 0;
            return rc;
        }
    }

    for (uint32_t r = 0; r < M; r++) {
        convert_fp16_to_bf16_row(C_bf16 + (size_t)r * c_row_stride_elems + c_col_offset, g_c_buf + (size_t)r * N, N);
    }
    return 0;
}


size_t tf_hmx_moe_layer_q2s_bytes(uint32_t K, uint32_t mi) {
    if ((K & 63u) != 0 || (K % 512u) != 0 || (mi & 63u) != 0 || mi == 0) return 0;
    size_t g = tf_hmx_q2s_bytes(mi, K);
    size_t d = tf_hmx_q2s_bytes(K, mi);
    if (g == 0 || d == 0) return 0;
    return 8u * (2u * g + d);
}

/* Same, for the fp8-scale compressed (10240 B/tile) layout: 7,864,320 B at
 * K=2048, mi=512. */
size_t tf_hmx_moe_layer_q2f8_bytes(uint32_t K, uint32_t mi) {
    if ((K & 63u) != 0 || (K % 512u) != 0 || (mi & 63u) != 0 || mi == 0) return 0;
    size_t g = tf_hmx_q2f8_bytes(mi, K);
    size_t d = tf_hmx_q2f8_bytes(K, mi);
    if (g == 0 || d == 0) return 0;
    return 8u * (2u * g + d);
}

/* Pack one matrix into fp8-scale tiles: 8192 B weights (vlut4 layout, same as
 * pack_q2s_into) + 2048 B fp8 scales at h*1024 + g*32 + n. */
static void pack_q2f8_into(uint8_t *dst_base, const uint8_t *w_q2, const uint8_t *s_fp8,
                           uint32_t n_out, uint32_t k_in) {
    uint32_t n_ntiles = n_out / 64u;
    uint32_t n_ktiles = k_in / 512u;
    size_t row_bytes = (size_t)k_in / 4u;
    size_t s_row_bytes = (size_t)k_in / 16u;
    uint8_t *out = dst_base;

    for (uint32_t ni = 0; ni < n_ntiles; ni++) {
        uint32_t n0 = ni * 64u;
        for (uint32_t kti = 0; kti < n_ktiles; kti++) {
            uint16_t *wt = (uint16_t *)out;
            uint8_t *st = out + 8192u;
            for (uint32_t h = 0; h < 2u; h++) {
                for (uint32_t g = 0; g < 32u; g++) {
                    size_t wbase = (size_t)h * 2048u + (size_t)g * 64u;
                    for (uint32_t n = 0; n < 32u; n++) {
                        uint32_t row = n0 + h * 32u + n;
                        const uint8_t *wrow = w_q2 + (size_t)row * row_bytes
                                            + (size_t)kti * 128u;
                        st[(size_t)h * 1024u + (size_t)g * 32u + n] =
                            s_fp8[(size_t)row * s_row_bytes + (size_t)kti * 32u + g];
                        for (uint32_t kk = 0; kk < 2u; kk++) {
                            uint16_t hw = 0;
                            for (uint32_t kp = 0; kp < 8u; kp++) {
                                uint32_t k = 16u * g + 2u * kp + kk;
                                uint32_t byte = k >> 2;
                                uint32_t sh = (k & 3u) * 2u;
                                uint32_t code = (wrow[byte] >> sh) & 3u;
                                hw |= (uint16_t)(code << (2u * kp));
                            }
                            wt[wbase + 2u * n + kk] = hw;
                        }
                    }
                }
            }
            out += 10240u;
        }
    }
}

void *tf_hmx_pack_moe_layer_q2f8(const uint8_t *w_q2_8, const uint8_t *s_fp8_8,
                                 uint32_t K, uint32_t mi) {
    if (!g_ready || !p_rpcmem_alloc) return NULL;
    size_t total = tf_hmx_moe_layer_q2f8_bytes(K, mi);
    if (total == 0) return NULL;
    uint8_t *dst_base = (uint8_t *)p_rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)total);
    if (!dst_base) return NULL;

    size_t w_gate = (size_t)mi * (K / 16u) * 4u;
    size_t w_down = (size_t)K * (mi / 16u) * 4u;
    size_t s_gate = (size_t)mi * (K / 16u);
    size_t s_down = (size_t)K * (mi / 16u);
    size_t g_pack = tf_hmx_q2f8_bytes(mi, K);
    size_t d_pack = tf_hmx_q2f8_bytes(K, mi);

    const uint8_t *wp = w_q2_8;
    const uint8_t *sp = s_fp8_8;
    uint8_t *out = dst_base;
    for (uint32_t e = 0; e < 8u; e++) {
        pack_q2f8_into(out, wp, sp, mi, K);
        wp += w_gate; sp += s_gate; out += g_pack;
        pack_q2f8_into(out, wp, sp, mi, K);
        wp += w_gate; sp += s_gate; out += g_pack;
        pack_q2f8_into(out, wp, sp, K, mi);
        wp += w_down; sp += s_down; out += d_pack;
    }
    return dst_base;
}

/* Host-timed microbench through FastRPC. Returns ms/op (or <0 on error). */
int tf_hmx_moe_bench(const void *B_rpcmem, uint32_t K, uint32_t mi,
                     uint32_t op, uint32_t n_iter, double *ms_out) {
    if (!B_rpcmem || !ms_out) return -1;
    if (!g_ready) { if (tf_hmx_reconnect() != 0) return -1; }
    size_t tiles_per_exp = 2u * (size_t)(mi / 64u) * (K / 512u)
                         + (size_t)(K / 64u) * (mi / 512u);
    size_t total_tiles = 8u * tiles_per_exp;
    size_t b_bytes = total_tiles * ((op == 4 || op == 7 || op == 11 || op == 15 || op == 16) ? 10240u : 16384u);

    static int g_bench_sum[1] __attribute__((aligned(128)));
    g_bench_sum[0] = 0;
    uint32_t primIn[6];
    memset(primIn, 0, sizeof(primIn));
    primIn[0] = (uint32_t)b_bytes;
    primIn[1] = K;
    primIn[2] = mi;
    primIn[3] = op;
    primIn[4] = n_iter;
    primIn[5] = 1u;   /* OUT_SUM length */

    remote_arg pra[3];
    memset(pra, 0, sizeof(pra));
    pra[0].buf.pv = primIn;
    pra[0].buf.nLen = sizeof(primIn);
    pra[1].buf.pv = (void *)B_rpcmem;
    pra[1].buf.nLen = b_bytes;
    pra[2].buf.pv = g_bench_sum;
    pra[2].buf.nLen = 4u;

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    int rc = p_handle_invoke(g_h, REMOTE_SCALARS_MAKEX(0, 6, 2, 1, 0, 0), pra);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    if (rc != 0) {
        fprintf(stderr, "VK_HMX_MOE_BENCH_ERR rc=0x%x op=%u\n", rc, op);
        if (tf_hmx_reconnect() == 0) {
            clock_gettime(CLOCK_MONOTONIC, &t0);
            rc = p_handle_invoke(g_h, REMOTE_SCALARS_MAKEX(0, 6, 2, 1, 0, 0), pra);
            clock_gettime(CLOCK_MONOTONIC, &t1);
        }
        if (rc != 0) { g_ready = 0; return rc; }
    }
    double ms = ((t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) * 1e-6);
    *ms_out = ms / (double)n_iter;
    return 0;
}

/* mode 0 = 16384 B fp16-scale tiles, mode 1 = 10240 B fp8-scale tiles.
 * prof_out (8 floats) filled when prof_out != NULL. */
int tf_hmx_moe_layer_x(
    const uint16_t *A_bf16,
    const void *B_rpcmem,
    const float *gs,
    const float *weights,
    uint16_t *OUT_bf16,
    uint32_t K,
    uint32_t mi,
    uint32_t mode,
    int do_prof,
    float *prof_out
) {
    if (!B_rpcmem || !gs || !weights || !OUT_bf16) return -1;
    if (!g_ready) {
        if (tf_hmx_reconnect() != 0) return -1;
    }
    if ((K % 512u) != 0 || (mi & 63u) != 0 || mi == 0) return -2;
    size_t b_bytes = (mode == 1) ? tf_hmx_moe_layer_q2f8_bytes(K, mi)
                          : tf_hmx_moe_layer_q2s_bytes(K, mi);
    if (b_bytes == 0 || K > g_a_cap || K > g_c_cap) return -3;

    for (uint32_t i = 0; i < K; i++) g_a_buf[i] = bf16_to_fp16(A_bf16[i]);

    static float g_prof_buf[8] __attribute__((aligned(128)));
    for (int i = 0; i < 8; i++) g_prof_buf[i] = 0.0f;

    uint32_t primIn[10];
    memset(primIn, 0, sizeof(primIn));
    primIn[0] = K;
    primIn[1] = (uint32_t)b_bytes;
    primIn[2] = 24u;
    primIn[3] = 8u;
    primIn[4] = K;
    primIn[5] = mi;
    primIn[6] = mode;
    primIn[7] = do_prof ? 1u : 0u;
    primIn[8] = 8u;   /* PROF length */
    primIn[9] = K;    /* OUT_fp16 length */

    remote_arg pra[7];
    memset(pra, 0, sizeof(pra));
    pra[0].buf.pv = primIn;
    pra[0].buf.nLen = sizeof(primIn);
    pra[1].buf.pv = g_a_buf;
    pra[1].buf.nLen = K * 2u;
    pra[2].buf.pv = (void *)B_rpcmem;
    pra[2].buf.nLen = b_bytes;
    pra[3].buf.pv = (void *)gs;
    pra[3].buf.nLen = 24u * 4u;
    pra[4].buf.pv = (void *)weights;
    pra[4].buf.nLen = 8u * 4u;
    pra[5].buf.pv = g_prof_buf;
    pra[5].buf.nLen = 8u * 4u;
    pra[6].buf.pv = g_c_buf;
    pra[6].buf.nLen = K * 2u;

    int rc = p_handle_invoke(g_h, REMOTE_SCALARS_MAKEX(0, 7, 5, 2, 0, 0), pra);
    if (rc != 0) {
        fprintf(stderr, "VK_HMX_MOE_X_INVOKE_ERR rc=0x%x - attempting FastRPC reconnect\n", rc);
        if (tf_hmx_reconnect() == 0) {
            rc = p_handle_invoke(g_h, REMOTE_SCALARS_MAKEX(0, 7, 5, 2, 0, 0), pra);
        }
        if (rc != 0) {
            fprintf(stderr, "VK_HMX_MOE_X_INVOKE_FAIL_AFTER_RECONNECT rc=0x%x\n", rc);
            g_ready = 0;
            return rc;
        }
    }

    if (prof_out) for (int i = 0; i < 8; i++) prof_out[i] = g_prof_buf[i];
    for (uint32_t i = 0; i < K; i++) OUT_bf16[i] = fp16_to_bf16(g_c_buf[i]);
    return 0;
}

void *tf_hmx_pack_moe_layer_q2s(const uint8_t *w_q2_8, const uint8_t *s_fp8_8, uint32_t K, uint32_t mi) {
    if (!g_ready || !p_rpcmem_alloc) return NULL;
    size_t total = tf_hmx_moe_layer_q2s_bytes(K, mi);
    if (total == 0) return NULL;
    uint8_t *dst_base = (uint8_t *)p_rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)total);
    if (!dst_base) return NULL;

    size_t w_gate = (size_t)mi * (K / 16u) * 4u;
    size_t w_down = (size_t)K * (mi / 16u) * 4u;
    size_t s_gate = (size_t)mi * (K / 16u);
    size_t s_down = (size_t)K * (mi / 16u);
    size_t g_pack = tf_hmx_q2s_bytes(mi, K);
    size_t d_pack = tf_hmx_q2s_bytes(K, mi);

    const uint8_t *wp = w_q2_8;
    const uint8_t *sp = s_fp8_8;
    uint8_t *out = dst_base;
    for (uint32_t e = 0; e < 8u; e++) {
        pack_q2s_into(out, wp, sp, mi, K);            /* gate */
        wp += w_gate; sp += s_gate; out += g_pack;
        pack_q2s_into(out, wp, sp, mi, K);            /* up */
        wp += w_gate; sp += s_gate; out += g_pack;
        pack_q2s_into(out, wp, sp, K, mi);            /* down */
        wp += w_down; sp += s_down; out += d_pack;
    }
    return dst_base;
}

int tf_hmx_moe_layer_bf16(
    const uint16_t *A_bf16,
    const void *B_q2s_rpcmem,
    const float *gs,
    const float *weights,
    uint16_t *OUT_bf16,
    uint32_t K,
    uint32_t mi
) {
    if (!B_q2s_rpcmem || !gs || !weights || !OUT_bf16) return -1;
    if (!g_ready) {
        if (tf_hmx_reconnect() != 0) return -1;
    }
    if ((K % 512u) != 0 || (mi & 63u) != 0 || mi == 0) return -2;
    size_t b_bytes = tf_hmx_moe_layer_q2s_bytes(K, mi);
    if (b_bytes == 0 || K > g_a_cap || K > g_c_cap) return -3;

    for (uint32_t i = 0; i < K; i++) g_a_buf[i] = bf16_to_fp16(A_bf16[i]);

    uint32_t primIn[7];
    memset(primIn, 0, sizeof(primIn));
    primIn[0] = K;              /* A_fp16 length */
    primIn[1] = (uint32_t)b_bytes;
    primIn[2] = 24u;            /* gs length */
    primIn[3] = 8u;             /* weights length */
    primIn[4] = K;
    primIn[5] = mi;
    primIn[6] = K;              /* OUT_fp16 length (skeleton asserts 28 bytes) */

    remote_arg pra[6];
    memset(pra, 0, sizeof(pra));
    pra[0].buf.pv = primIn;
    pra[0].buf.nLen = sizeof(primIn);
    pra[1].buf.pv = g_a_buf;
    pra[1].buf.nLen = K * 2u;
    pra[2].buf.pv = (void *)B_q2s_rpcmem;
    pra[2].buf.nLen = b_bytes;
    pra[3].buf.pv = (void *)gs;
    pra[3].buf.nLen = 24u * 4u;
    pra[4].buf.pv = (void *)weights;
    pra[4].buf.nLen = 8u * 4u;
    pra[5].buf.pv = g_c_buf;
    pra[5].buf.nLen = K * 2u;

    int rc = p_handle_invoke(g_h, REMOTE_SCALARS_MAKEX(0, 5, 5, 1, 0, 0), pra);
    if (rc != 0) {
        fprintf(stderr, "VK_HMX_MOE_INVOKE_ERR rc=0x%x - attempting FastRPC reconnect\n", rc);
        if (tf_hmx_reconnect() == 0) {
            rc = p_handle_invoke(g_h, REMOTE_SCALARS_MAKEX(0, 5, 5, 1, 0, 0), pra);
        }
        if (rc != 0) {
            fprintf(stderr, "VK_HMX_MOE_INVOKE_FAIL_AFTER_RECONNECT rc=0x%x\n", rc);
            g_ready = 0;
            return rc;
        }
    }

    for (uint32_t i = 0; i < K; i++) OUT_bf16[i] = fp16_to_bf16(g_c_buf[i]);
    return 0;
}

/* M-batched fused MoE layer (prefill). A_bf16 is M x K row-major, OUT_bf16 is
 * M x K, weights is M x 8 (per-token router weights, row-major). mode 0/1/2 as
 * in moe_layer_m (2 = fp16-scale tiles with the vec2 dequant).
 * prof_out (8 floats, may be NULL): pack_a, gate, up, silu, pack_act, down,
 * final, total ms (summed over internal 128-row chunks). */
int tf_hmx_moe_layer_m(
    const uint16_t *A_bf16,
    const void *B_rpcmem,
    const float *gs,
    const float *weights,
    uint16_t *OUT_bf16,
    uint32_t K,
    uint32_t mi,
    uint32_t M,
    uint32_t mode,
    int do_prof,
    float *prof_out
) {
    if (!B_rpcmem || !gs || !weights || !OUT_bf16 || M == 0) return -1;
    if (!g_ready) {
        if (tf_hmx_reconnect() != 0) return -1;
    }
    if ((K % 512u) != 0 || (mi & 63u) != 0 || mi == 0 || M > 128u) return -2;
    size_t b_bytes = (mode == 1) ? tf_hmx_moe_layer_q2f8_bytes(K, mi)
                          : tf_hmx_moe_layer_q2s_bytes(K, mi);
    if (b_bytes == 0 || M * K > g_a_cap || M * K > g_c_cap) return -3;

    for (uint32_t r = 0; r < M; r++)
        convert_bf16_to_fp16_row(g_a_buf + (size_t)r * K, A_bf16 + (size_t)r * K, K);

    static float g_prof_buf[8] __attribute__((aligned(128)));
    for (int i = 0; i < 8; i++) g_prof_buf[i] = 0.0f;

    uint32_t primIn[12];
    memset(primIn, 0, sizeof(primIn));
    primIn[0] = M * K;            /* A_fp16 length */
    primIn[1] = (uint32_t)b_bytes;
    primIn[2] = 24u;              /* gs length */
    primIn[3] = M * 8u;           /* weights length */
    primIn[4] = K;
    primIn[5] = mi;
    primIn[6] = M;
    primIn[7] = mode;
    primIn[8] = do_prof ? 1u : 0u;
    primIn[9] = 8u;               /* PROF length */
    primIn[10] = M * K;           /* OUT_fp16 length */

    remote_arg pra[8];
    memset(pra, 0, sizeof(pra));
    pra[0].buf.pv = primIn;
    pra[0].buf.nLen = sizeof(primIn);
    pra[1].buf.pv = g_a_buf;
    pra[1].buf.nLen = M * K * 2u;
    pra[2].buf.pv = (void *)B_rpcmem;
    pra[2].buf.nLen = b_bytes;
    pra[3].buf.pv = (void *)gs;
    pra[3].buf.nLen = 24u * 4u;
    pra[4].buf.pv = (void *)weights;
    pra[4].buf.nLen = M * 8u * 4u;
    pra[5].buf.pv = g_prof_buf;
    pra[5].buf.nLen = 8u * 4u;
    pra[6].buf.pv = g_c_buf;
    pra[6].buf.nLen = M * K * 2u;
    /* pra[7] unused: moe_layer_m has 6 in buffers + 1 primIn + 2 rout = the
     * skeleton packs 7 input args and 2 output args, see IDL. */

    int rc = p_handle_invoke(g_h, REMOTE_SCALARS_MAKEX(0, 8, 5, 2, 0, 0), pra);
    if (rc != 0) {
        fprintf(stderr, "VK_HMX_MOE_M_INVOKE_ERR rc=0x%x - attempting FastRPC reconnect\n", rc);
        if (tf_hmx_reconnect() == 0) {
            rc = p_handle_invoke(g_h, REMOTE_SCALARS_MAKEX(0, 8, 5, 2, 0, 0), pra);
        }
        if (rc != 0) {
            fprintf(stderr, "VK_HMX_MOE_M_INVOKE_FAIL_AFTER_RECONNECT rc=0x%x\n", rc);
            g_ready = 0;
            return rc;
        }
    }

    if (prof_out) for (int i = 0; i < 8; i++) prof_out[i] = g_prof_buf[i];
    for (uint32_t r = 0; r < M; r++)
        convert_fp16_to_bf16_row(OUT_bf16 + (size_t)r * K, g_c_buf + (size_t)r * K, K);
    return 0;
}

/* ---- per-expert (single expert) variants for the prefill chunk path ---- */
size_t tf_hmx_moe_expert_q2s_bytes(uint32_t K, uint32_t mi) {
    if ((K & 63u) != 0 || (K % 512u) != 0 || (mi & 63u) != 0 || mi == 0) return 0;
    size_t g = tf_hmx_q2s_bytes(mi, K);
    size_t d = tf_hmx_q2s_bytes(K, mi);
    if (g == 0 || d == 0) return 0;
    return 2u * g + d;
}

/* rpcmem blob for ONE expert (gate, up, down). Free with tf_hmx_free_weight. */
void *tf_hmx_alloc_moe_expert_blob(uint32_t K, uint32_t mi) {
    if (!g_ready || !p_rpcmem_alloc) return NULL;
    size_t total = tf_hmx_moe_expert_q2s_bytes(K, mi);
    if (total == 0) return NULL;
    return p_rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)total);
}

int tf_hmx_pack_moe_expert_q2s_into(void *dst, const uint8_t *w_q2, const uint8_t *s_fp8,
                                    uint32_t K, uint32_t mi) {
    if (!dst || !w_q2 || !s_fp8) return -1;
    size_t g_pack = tf_hmx_q2s_bytes(mi, K);
    size_t d_pack = tf_hmx_q2s_bytes(K, mi);
    if (g_pack == 0 || d_pack == 0) return -2;
    size_t w_gate = (size_t)mi * (K / 16u) * 4u;
    size_t s_gate = (size_t)mi * (K / 16u);
    uint8_t *out = (uint8_t *)dst;
    const uint8_t *wp = w_q2;
    const uint8_t *sp = s_fp8;
    pack_q2s_into(out, wp, sp, mi, K);            /* gate */
    wp += w_gate; sp += s_gate; out += g_pack;
    pack_q2s_into(out, wp, sp, mi, K);            /* up */
    wp += w_gate; sp += s_gate; out += g_pack;
    pack_q2s_into(out, wp, sp, K, mi);            /* down */
    return 0;
}

/* M rows of ONE expert (method 9): OUT[m] = weights[m] * MoE_e(A[m]).
 * A_fp16 M x K, OUT_fp16 M x K, weights M floats, gs 3 floats. */
static int moe_expert_m_invoke(
    const void *B_rpcmem,
    const float *gs,
    const float *weights,
    uint32_t K,
    uint32_t mi,
    uint32_t M,
    uint32_t mode,
    int do_prof,
    float *prof_out
) {
    if (!B_rpcmem || !gs || !weights || M == 0) return -1;
    if (!g_ready) {
        if (tf_hmx_reconnect() != 0) return -1;
    }
    if ((K % 512u) != 0 || (mi & 63u) != 0 || mi == 0 || M > 128u) return -2;
    size_t b_bytes = tf_hmx_moe_expert_q2s_bytes(K, mi);
    if (b_bytes == 0 || M * K > g_a_cap || M * K > g_c_cap) return -3;

    static float g_prof_buf9[8] __attribute__((aligned(128)));
    for (int i = 0; i < 8; i++) g_prof_buf9[i] = 0.0f;

    uint32_t primIn[12];
    memset(primIn, 0, sizeof(primIn));
    primIn[0] = M * K;
    primIn[1] = (uint32_t)b_bytes;
    primIn[2] = 3u;
    primIn[3] = M;
    primIn[4] = K;
    primIn[5] = mi;
    primIn[6] = M;
    primIn[7] = mode;
    primIn[8] = do_prof ? 1u : 0u;
    primIn[9] = 8u;
    primIn[10] = M * K;

    remote_arg pra[8];
    memset(pra, 0, sizeof(pra));
    pra[0].buf.pv = primIn;
    pra[0].buf.nLen = sizeof(primIn);
    pra[1].buf.pv = g_a_buf;
    pra[1].buf.nLen = M * K * 2u;
    pra[2].buf.pv = (void *)B_rpcmem;
    pra[2].buf.nLen = b_bytes;
    pra[3].buf.pv = (void *)gs;
    pra[3].buf.nLen = 3u * 4u;
    pra[4].buf.pv = (void *)weights;
    pra[4].buf.nLen = M * 4u;
    pra[5].buf.pv = g_prof_buf9;
    pra[5].buf.nLen = 8u * 4u;
    pra[6].buf.pv = g_c_buf;
    pra[6].buf.nLen = M * K * 2u;

    int rc = p_handle_invoke(g_h, REMOTE_SCALARS_MAKEX(0, 9, 5, 2, 0, 0), pra);
    if (rc != 0) {
        fprintf(stderr, "VK_HMX_MOE_E_INVOKE_ERR rc=0x%x - attempting FastRPC reconnect\n", rc);
        if (tf_hmx_reconnect() == 0) {
            rc = p_handle_invoke(g_h, REMOTE_SCALARS_MAKEX(0, 9, 5, 2, 0, 0), pra);
        }
        if (rc != 0) {
            fprintf(stderr, "VK_HMX_MOE_E_INVOKE_FAIL_AFTER_RECONNECT rc=0x%x\n", rc);
            g_ready = 0;
            return rc;
        }
    }
    if (prof_out) for (int i = 0; i < 8; i++) prof_out[i] = g_prof_buf9[i];
    return 0;
}

int tf_hmx_moe_expert_m(
    const uint16_t *A_bf16,
    const void *B_rpcmem,
    const float *gs,
    const float *weights,
    uint16_t *OUT_bf16,
    uint32_t K,
    uint32_t mi,
    uint32_t M,
    uint32_t mode,
    int do_prof,
    float *prof_out
) {
    if (!B_rpcmem || !gs || !weights || !OUT_bf16 || M == 0) return -1;
    if (!g_ready) {
        if (tf_hmx_reconnect() != 0) return -1;
    }
    if ((K % 512u) != 0 || (mi & 63u) != 0 || mi == 0 || M > 128u) return -2;
    size_t b_bytes = tf_hmx_moe_expert_q2s_bytes(K, mi);
    if (b_bytes == 0 || M * K > g_a_cap || M * K > g_c_cap) return -3;

    for (uint32_t r = 0; r < M; r++)
        convert_bf16_to_fp16_row(g_a_buf + (size_t)r * K, A_bf16 + (size_t)r * K, K);

    int rc = moe_expert_m_invoke(B_rpcmem, gs, weights, K, mi, M, mode, do_prof, prof_out);
    if (rc != 0) return rc;
    for (uint32_t r = 0; r < M; r++)
        convert_fp16_to_bf16_row(OUT_bf16 + (size_t)r * K, g_c_buf + (size_t)r * K, K);
    return 0;
}

/* Host-fp16 variant: the caller writes the M x K fp16 activations straight
 * into tf_hmx_moe_a_ptr() and reads the fp16 result from tf_hmx_moe_o_ptr(),
 * so there is no extra bf16<->fp16 pass or copy on the host. */
int tf_hmx_moe_expert_m_inplace(
    const void *B_rpcmem,
    const float *gs,
    const float *weights,
    uint32_t K,
    uint32_t mi,
    uint32_t M,
    uint32_t mode
) {
    return moe_expert_m_invoke(B_rpcmem, gs, weights, K, mi, M, mode, 0, NULL);
}

uint16_t *tf_hmx_moe_a_ptr(void) { return g_a_buf; }
uint16_t *tf_hmx_moe_o_ptr(void) { return g_c_buf; }

#endif
