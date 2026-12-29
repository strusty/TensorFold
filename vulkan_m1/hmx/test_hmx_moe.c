/* Standalone fused-MoE-layer test: 8 Q2 experts (gate/up/down) + gs + router
 * weights + bf16 x -> bf16 OUT on the CDSP, in one FastRPC call.
 *
 * usage: test_hmx_moe <w_q2_8.bin> <s_fp8_8.bin> <a_bf16.bin> <gs.f32> <w.f32>
 *                     <K> <mi> <out_bf16.bin>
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
    if (argc < 9) {
        fprintf(stderr, "usage: %s <w_q2_8.bin> <s_fp8_8.bin> <a_bf16.bin> <gs.f32> <w.f32> <K> <mi> <out_bf16.bin>\n", argv[0]);
        return 2;
    }
    uint32_t K = (uint32_t)atoi(argv[6]);
    uint32_t mi = (uint32_t)atoi(argv[7]);
    uint32_t mode = (argc > 9) ? (uint32_t)atoi(argv[9]) : 0u;
    int do_prof = (argc > 10) ? atoi(argv[10]) : 0;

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
    if (alen < (size_t)K * 2u || glen < 24u * 4u || rlen < 8u * 4u) {
        fprintf(stderr, "a/gs/w too small\n"); return 3;
    }

    if (tf_hmx_init() != 0) { fprintf(stderr, "tf_hmx_init failed\n"); return 4; }

    size_t blob = (mode == 1) ? tf_hmx_moe_layer_q2f8_bytes(K, mi) : tf_hmx_moe_layer_q2s_bytes(K, mi);
    void *b = (mode == 1) ? tf_hmx_pack_moe_layer_q2f8(w, s, K, mi) : tf_hmx_pack_moe_layer_q2s(w, s, K, mi);
    if (!b) { fprintf(stderr, "pack moe layer failed (mode=%u)\n", mode); return 5; }
    fprintf(stderr, "packed moe blob: %zu bytes K=%u mi=%u mode=%u\n", blob, K, mi, mode);

    uint16_t *out = (uint16_t *)calloc((size_t)K, 2);
    if (!out) return 6;

    float prof[8];
    int rc = tf_hmx_moe_layer_x(a, b, gs, wt, out, K, mi, mode, 0, NULL);
    fprintf(stderr, "tf_hmx_moe_layer_x rc=%d\n", rc);
    if (rc != 0) return 7;

    for (int it = 0; it < 5; it++) tf_hmx_moe_layer_x(a, b, gs, wt, out, K, mi, mode, 0, NULL);
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int it = 0; it < 50; it++) tf_hmx_moe_layer_x(a, b, gs, wt, out, K, mi, mode, 0, NULL);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double ms = ((t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) * 1e-6) / 50.0;
    fprintf(stderr, "Q2_MOE_LAYER_TIME K=%u mi=%u mode=%u %.3f ms/layer\n", K, mi, mode, ms);

    if (do_prof) {
        uint32_t ops[22] = {0,1,2,3,4,5,6,7,8,10,11,12,13,15,16,17,18,19,20,21,22,23};
        double r[22];
        for (int oi = 0; oi < 22; oi++) {
            uint32_t op = ops[oi];
            /* ops 0..3,5,6,8,12,13 read 16384-B tiles: only valid on mode 0 blob;
             * ops 4,7,11,15,16 read 10240-B tiles: only valid on mode 1 blob. */
            int is_f8op = (op == 4 || op == 7 || op == 11 || op == 15 || op == 16);
            int is_v2op = (op == 20 || op == 21 || op == 22);
            if (op == 23) { r[oi] = 0.0; continue; }
            if ((mode == 1) != is_f8op) { r[oi] = 0.0; continue; }
            if (is_v2op && mode == 1) { r[oi] = 0.0; continue; }
            double ms = 0.0;
            int rcb = tf_hmx_moe_bench(b, K, mi, op, 10, &ms);
            r[oi] = (rcb == 0) ? ms : -1.0;
        }
        fprintf(stderr, "Q2_MOE_LAYER_PROF raw_read=%.3f dequant=%.3f hmx=%.3f one_matrix=%.3f dequant_fp8=%.3f deq_pf=%.3f deq_hmx_pf=%.3f f8_deq_hmx_pf=%.3f tilebody=%.3f overhead=%.3f f8_tilebody=%.3f epilogue=%.3f final=%.3f f8_raw_read=%.3f f8_deq_pf=%.3f silu=%.3f wsum=%.3f packact=%.3f deq2_pf=%.3f deq2_hmx_pf=%.3f deq2_nopf=%.3f\n",
                r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11], r[12], r[13], r[14], r[15], r[16], r[17], r[18], r[19], r[20]);
    }

    FILE *fo = fopen(argv[8], "wb");
    if (!fo) { fprintf(stderr, "open out failed\n"); return 8; }
    fwrite(out, 2, (size_t)K, fo);
    fclose(fo);

    tf_hmx_free_weight(b);
    tf_hmx_shutdown();
    free(w); free(s); free(a); free(gs); free(wt); free(out);
    return 0;
}
