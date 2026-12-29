/* Standalone batched (prefill) fused-MoE-layer test: 8 Q2 experts
 * (gate/up/down) + gs + per-token router weights + M x K bf16 x ->
 * M x K bf16 OUT on the CDSP, in one FastRPC call.
 *
 * usage: test_hmx_moe_m <w_q2_8.bin> <s_fp8_8.bin> <a_bf16_MxK.bin> <gs.f32>
 *                       <w_Mx8.f32> <K> <mi> <M> <out_bf16.bin> [mode] [do_prof]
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
    if (argc < 10) {
        fprintf(stderr, "usage: %s <w_q2_8.bin> <s_fp8_8.bin> <a_bf16.bin> <gs.f32> <w.f32> <K> <mi> <M> <out_bf16.bin> [mode] [do_prof]\n", argv[0]);
        return 2;
    }
    uint32_t K = (uint32_t)atoi(argv[6]);
    uint32_t mi = (uint32_t)atoi(argv[7]);
    uint32_t M = (uint32_t)atoi(argv[8]);
    uint32_t mode = (argc > 10) ? (uint32_t)atoi(argv[10]) : 0u;
    int do_prof = (argc > 11) ? atoi(argv[11]) : 0;

    size_t wlen = 0, slen = 0, alen = 0, glen = 0, rlen = 0;
    uint8_t *w = (uint8_t *)slurp(argv[1], &wlen);
    uint8_t *s = (uint8_t *)slurp(argv[2], &slen);
    uint16_t *a = (uint16_t *)slurp(argv[3], &alen);
    float *gs = (float *)slurp(argv[4], &glen);
    float *wt = (float *)slurp(argv[5], &rlen);
    if (!w || !s || !a || !gs || !wt) return 3;
    if (wlen < 8u * (2u * (size_t)mi * (K / 16u) * 4u + (size_t)K * (mi / 16u) * 4u)) {
        fprintf(stderr, "w_q2_8.bin too small: %zu\n", wlen); return 3;
    }
    if (slen < 8u * (2u * (size_t)mi * (K / 16u) + (size_t)K * (mi / 16u))) {
        fprintf(stderr, "s_fp8_8.bin too small: %zu\n", slen); return 3;
    }
    if (alen < (size_t)M * K * 2u || glen < 24u * 4u || rlen < (size_t)M * 8u * 4u) {
        fprintf(stderr, "a(M=%u)/gs/w too small: a=%zu w=%zu\n", M, alen, rlen); return 3;
    }

    if (tf_hmx_init() != 0) { fprintf(stderr, "tf_hmx_init failed\n"); return 4; }

    size_t blob = (mode == 1) ? tf_hmx_moe_layer_q2f8_bytes(K, mi) : tf_hmx_moe_layer_q2s_bytes(K, mi);
    void *b = (mode == 1) ? tf_hmx_pack_moe_layer_q2f8(w, s, K, mi) : tf_hmx_pack_moe_layer_q2s(w, s, K, mi);
    if (!b) { fprintf(stderr, "pack moe layer failed (mode=%u)\n", mode); return 5; }
    fprintf(stderr, "packed moe blob: %zu bytes K=%u mi=%u M=%u mode=%u\n", blob, K, mi, M, mode);

    uint16_t *out = (uint16_t *)calloc((size_t)M * K, 2);
    if (!out) return 6;

    float prof[8];
    for (int i = 0; i < 8; i++) prof[i] = 0.0f;
    int rc = tf_hmx_moe_layer_m(a, b, gs, wt, out, K, mi, M, mode, 0, NULL);
    fprintf(stderr, "tf_hmx_moe_layer_m rc=%d\n", rc);
    if (rc != 0) return 7;

    int iters = (M <= 16) ? 20 : 10;
    for (int it = 0; it < 3; it++) tf_hmx_moe_layer_m(a, b, gs, wt, out, K, mi, M, mode, 0, NULL);
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int it = 0; it < iters; it++) tf_hmx_moe_layer_m(a, b, gs, wt, out, K, mi, M, mode, 0, NULL);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double ms = ((t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) * 1e-6) / (double)iters;
    fprintf(stderr, "Q2_MOE_LAYER_M_TIME K=%u mi=%u M=%u mode=%u %.3f ms/layer %.4f ms/token\n",
            K, mi, M, mode, ms, ms / (double)M);

    if (do_prof) {
        tf_hmx_moe_layer_m(a, b, gs, wt, out, K, mi, M, mode, 1, prof);
        fprintf(stderr, "Q2_MOE_LAYER_M_PROF pack_a=%.3f gate=%.3f up=%.3f silu=%.3f pack_act=%.3f down=%.3f final=%.3f total=%.3f\n",
                prof[0], prof[1], prof[2], prof[3], prof[4], prof[5], prof[6], prof[7]);
    }

    FILE *fo = fopen(argv[9], "wb");
    if (!fo) { fprintf(stderr, "open out failed\n"); return 8; }
    fwrite(out, 2, (size_t)M * K, fo);
    fclose(fo);

    tf_hmx_free_weight(b);
    tf_hmx_shutdown();
    free(w); free(s); free(a); free(gs); free(wt); free(out);
    return 0;
}
