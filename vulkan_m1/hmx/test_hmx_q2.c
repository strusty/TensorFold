/* Standalone Q2->HMX test: loads a 2-bit gate matrix + bf16 activations, runs
 * tf_hmx_gemm_q2_bf16 on the CDSP, writes C_bf16 for comparison against a CPU
 * reference computed on the host.
 *
 * usage: test_hmx_q2 <w_q2.bin> <a_bf16.bin> <M> <K> <N> <c_out.bin>
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include "vk_hmx_bridge.h"

static void *slurp(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "open %s failed\n", path); return NULL; }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *p = malloc((size_t)n);
    if (!p) { fclose(f); return NULL; }
    if (fread(p, 1, (size_t)n, f) != (size_t)n) { free(p); fclose(f); return NULL; }
    fclose(f);
    *len = (size_t)n;
    return p;
}

int main(int argc, char **argv) {
    if (argc < 7) {
        fprintf(stderr, "usage: %s <w_q2.bin> <a_bf16.bin> <M> <K> <N> <c_out.bin>\n", argv[0]);
        return 2;
    }
    uint32_t M = (uint32_t)atoi(argv[3]);
    uint32_t K = (uint32_t)atoi(argv[4]);
    uint32_t N = (uint32_t)atoi(argv[5]);

    size_t wlen = 0, alen = 0;
    uint8_t *w = (uint8_t *)slurp(argv[1], &wlen);
    uint16_t *a = (uint16_t *)slurp(argv[2], &alen);
    if (!w || !a) return 3;

    size_t w_need = (size_t)N * (K / 16u) * 4u;
    size_t a_need = (size_t)M * K * 2u;
    if (wlen < w_need) { fprintf(stderr, "w_q2.bin too small: %zu < %zu\n", wlen, w_need); return 3; }
    if (alen < a_need) { fprintf(stderr, "a_bf16.bin too small: %zu < %zu\n", alen, a_need); return 3; }

    if (tf_hmx_init() != 0) { fprintf(stderr, "tf_hmx_init failed\n"); return 4; }

    void *b = tf_hmx_pack_q2_from_vk(w, N, K);
    if (!b) { fprintf(stderr, "tf_hmx_pack_q2_from_vk failed\n"); return 5; }
    fprintf(stderr, "packed q2 weight: %zu bytes for N=%u K=%u (expect %zu)\n",
            tf_hmx_q2_bytes(N, K), N, K, tf_hmx_q2_bytes(N, K));

    uint16_t *c = (uint16_t *)calloc((size_t)M * N, 2);
    if (!c) return 6;

    int rc = tf_hmx_gemm_q2_bf16(a, K, b, c, N, 0, M, K, N);
    fprintf(stderr, "tf_hmx_gemm_q2_bf16 rc=%d M=%u K=%u N=%u\n", rc, M, K, N);
    if (rc != 0) return 7;

    /* warm + time 50 invocations */
    for (int it = 0; it < 5; it++) tf_hmx_gemm_q2_bf16(a, K, b, c, N, 0, M, K, N);
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int it = 0; it < 50; it++) tf_hmx_gemm_q2_bf16(a, K, b, c, N, 0, M, K, N);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double ms = ((t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) * 1e-6) / 50.0;
    fprintf(stderr, "Q2_GEMM_TIME M=%u K=%u N=%u %.3f ms/call (%.2f GFLOP/s at 2*M*K*N)\n",
            M, K, N, ms, (2.0 * M * K * N) / (ms * 1e6));

    FILE *fo = fopen(argv[6], "wb");
    if (!fo) { fprintf(stderr, "open out failed\n"); return 8; }
    fwrite(c, 2, (size_t)M * N, fo);
    fclose(fo);

    tf_hmx_free_weight(b);
    tf_hmx_shutdown();
    free(w); free(a); free(c);
    return 0;
}
