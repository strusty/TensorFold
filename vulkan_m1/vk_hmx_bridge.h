#ifndef TF_VK_HMX_BRIDGE_H
#define TF_VK_HMX_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Initialize Hexagon v81 CDSP HMX session via dlopen("libcdsprpc.so").
 * Returns 0 on success (HMX ready), non-zero if unavailable (safe fallback to Vulkan).
 */
int tf_hmx_init(void);

/* Returns 1 if HMX session is active, 0 otherwise. */
int tf_hmx_ready(void);

/* Close HMX session and free internal scratch ION buffers. */
void tf_hmx_shutdown(void);

/* Byte size required for a Q4 HMX weight matrix of shape [N_out x K_in] (K%512==0, N%64==0). */
size_t tf_hmx_q4_bytes(uint32_t n_out, uint32_t k_in);

/*
 * Allocate ION rpcmem buffer and repack vk_engine loadQ4Chunked weights:
 *   w_q4: [n_out, k_in/2] packed uint4 (lo nibble = even k, hi nibble = odd k)
 *   sc_bf16: [n_out, k_in/64] bf16 group-64 scales
 *   bi_bf16: [n_out, k_in/64] bf16 group-64 biases
 * Returns rpcmem pointer (free with tf_hmx_free_weight), or NULL on error.
 */
void *tf_hmx_pack_q4_from_vk(
    const uint8_t *w_q4,
    const uint16_t *sc_bf16,
    const uint16_t *bi_bf16,
    uint32_t n_out,
    uint32_t k_in
);

void tf_hmx_free_weight(void *ptr);

/*
 * Compute C_bf16[M x N_out] = A_bf16[M x K_in] @ W_q4^T on Hexagon v81 HMX.
 * Supports any 1 <= M <= 128, K_in % 512 == 0, N_out % 64 == 0.
 * out_stride_elems: row stride of C_bf16 in uint16 elements (>= N_out).
 * out_col_offset: column offset inside each row of C_bf16 (e.g. for packing Q/K/V or QKV/Z).
 * Returns 0 on success, non-zero on error.
 */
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
);

/* Byte size required for a Q2 (2-bit) HMX weight matrix of shape [N_out x K_in] (K%512==0, N%64==0). */
size_t tf_hmx_q2_bytes(uint32_t n_out, uint32_t k_in);

/*
 * Allocate ION rpcmem buffer and repack a vk_engine 2-bit expert matrix
 * (w_q2: [n_out, k_in/16] little-endian uint32, 16 codes per word, weight i at
 * bits 2*(i%16), codebook {+1.0772,+3.9342,-1.0772,-3.9342}) into HMX crouton
 * Q2 tiles (8192 bytes per 512x64 tile). Returns rpcmem pointer, or NULL.
 */
void *tf_hmx_pack_q2_from_vk(const uint8_t *w_q2, uint32_t n_out, uint32_t k_in);

/* Byte size of a Q2+scale weight matrix: (N/64)*(K/512)*16384. */
size_t tf_hmx_q2s_bytes(uint32_t n_out, uint32_t k_in);

/*
 * Same as tf_hmx_pack_q2_from_vk, but s_fp8 is the vk_engine fp8 E4M3 scale
 * array for the same matrix: [n_out, k_in/16] bytes, one scale per 16-weight
 * block. Each HMX tile becomes 16384 bytes in the transposed vlut4 layout
 * (see hmx_prefill.idl gemm_q2s): 8192 weight + 8192 fp16 scales.
 */
void *tf_hmx_pack_q2s_from_vk(const uint8_t *w_q2, const uint8_t *s_fp8, uint32_t n_out, uint32_t k_in);

/* C_bf16 = gs * A_bf16 @ (dequant_q2(W) * S)^T on Hexagon v81 HMX. */
int tf_hmx_gemm_q2s_bf16(
    const uint16_t *A_bf16,
    uint32_t a_row_stride_elems,
    const void *B_q2s_rpcmem,
    uint16_t *C_bf16,
    uint32_t c_row_stride_elems,
    uint32_t c_col_offset,
    uint32_t M,
    uint32_t K,
    uint32_t N,
    float gs
);

/* C_bf16[M x N] = A_bf16[M x K] @ dequant_q2(W)^T on Hexagon v81 HMX (no fp8 block scale yet). */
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
);


/* Byte size of the packed 8-expert MoE layer blob for hidden K, intermediate mi. */
size_t tf_hmx_moe_layer_q2s_bytes(uint32_t K, uint32_t mi);

/*
 * Pack 8 MoE experts (vk_engine 2-bit layout) into one rpcmem buffer for the
 * fused moe_layer_q2s DSP method. Per expert: gate [mi x K], up [mi x K],
 * down [K x mi]; w_q2_8 holds the raw 2-bit words of all 24 matrices back to
 * back (each [n_out, k_in/16] uint32), s_fp8_8 the matching fp8 E4M3 scales
 * (each [n_out, k_in/16] bytes), in gate, up, down order per expert.
 * Returns an rpcmem pointer (free with tf_hmx_free_weight), or NULL.
 */
void *tf_hmx_pack_moe_layer_q2s(const uint8_t *w_q2_8, const uint8_t *s_fp8_8, uint32_t K, uint32_t mi);

/*
 * One fused MoE layer for a single token (M=1): 8 experts, gate/up/silu/down
 * and the router-weighted sum in one FastRPC call.
 *   A_bf16: 1 x K bf16 activations
 *   B_q2s_rpcmem: packed blob from tf_hmx_pack_moe_layer_q2s
 *   gs: 24 floats (gate/up/down per expert)
 *   weights: 8 router weights
 *   OUT_bf16: 1 x K bf16 output
 * Returns 0 on success.
 */
int tf_hmx_moe_layer_bf16(
    const uint16_t *A_bf16,
    const void *B_q2s_rpcmem,
    const float *gs,
    const float *weights,
    uint16_t *OUT_bf16,
    uint32_t K,
    uint32_t mi
);

/* fp8-scale compressed variant: 10,240 B tiles (8192 w + 2048 fp8 E4M3). */
size_t tf_hmx_q2f8_bytes(uint32_t n_out, uint32_t k_in);
size_t tf_hmx_moe_layer_q2f8_bytes(uint32_t K, uint32_t mi);
void *tf_hmx_pack_moe_layer_q2f8(const uint8_t *w_q2_8, const uint8_t *s_fp8_8, uint32_t K, uint32_t mi);

/* Host-timed microbench (op 0 raw read, 1 dequant fp16, 2 hmx mpy,
 * 3 one matrix dequant+mpy, 4 dequant fp8 compressed). ms/op in *ms_out. */
int tf_hmx_moe_bench(const void *B_rpcmem, uint32_t K, uint32_t mi,
                     uint32_t op, uint32_t n_iter, double *ms_out);

/* mode 0 = fp16-scale tiles (16384 B), mode 1 = fp8-scale tiles (10240 B).
 * prof_out (8 floats, may be NULL): [0]=raw_read_ms [1]=dequant_ms [2]=hmx_ms
 * [3]=one_matrix_ms [4]=raw_read_fp8_ms [5]=dequant_fp8_ms [6..7]=0. */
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
);

/* M-batched fused MoE layer (prefill), M <= 128. A_bf16 is M x K row-major,
 * OUT_bf16 M x K, weights M x 8 (per-token router weights). mode 0 = fp16
 * scale tiles, 1 = fp8 tiles, 2 = fp16 scale tiles with the vec2 dequant.
 * prof_out (8 floats, may be NULL): pack_a, gate, up, silu, pack_act, down,
 * final, total ms. Returns 0 on success. */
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
);

/* ---- per-expert (single expert) variants for the prefill chunk path ---- */
size_t tf_hmx_moe_expert_q2s_bytes(uint32_t K, uint32_t mi);
void *tf_hmx_alloc_moe_expert_blob(uint32_t K, uint32_t mi);
int tf_hmx_pack_moe_expert_q2s_into(void *dst, const uint8_t *w_q2, const uint8_t *s_fp8,
                                    uint32_t K, uint32_t mi);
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
);

/* Host-fp16 variant of moe_expert_m: caller fills tf_hmx_moe_a_ptr() with M*K
 * fp16 values and reads the fp16 output from tf_hmx_moe_o_ptr(). */
int tf_hmx_moe_expert_m_inplace(
    const void *B_rpcmem,
    const float *gs,
    const float *weights,
    uint32_t K,
    uint32_t mi,
    uint32_t M,
    uint32_t mode
);
uint16_t *tf_hmx_moe_a_ptr(void);
uint16_t *tf_hmx_moe_o_ptr(void);

#ifdef __cplusplus
}
#endif

#endif
