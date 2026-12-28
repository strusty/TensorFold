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

#ifdef __cplusplus
}
#endif

#endif
