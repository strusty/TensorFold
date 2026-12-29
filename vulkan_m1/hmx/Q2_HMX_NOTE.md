# HMX Q2 (2-bit) MoE expert GEMM prototype

Status: numerically verified on the S26 Ultra CDSP (Hexagon v81), 2026-12-28.

## What was added

| file | change |
|---|---|
| `vulkan_m1/hmx/hmx_prefill.idl` | `gemm_q2(A_fp16, B_q2, C_fp16, M, K, N)` = method index 3 |
| `vulkan_m1/hmx/hmx_prefill_dsp.c` | `hvx_dequant_q2_tile_to_vtcm`, `hmx_prefill_gemm_q2` |
| `vulkan_m1/vk_hmx_bridge.c` | `tf_hmx_q2_bytes`, `tf_hmx_pack_q2_from_vk`, `tf_hmx_gemm_q2_bf16` |
| `vulkan_m1/vk_hmx_bridge.h` | declarations of the three above |
| `vulkan_m1/hmx/test_hmx_q2.c` | standalone on-phone test binary (usage: `test_hmx_q2 w_q2.bin a_bf16.bin M K N c_out.bin`) |
| `vulkan_m1/hmx/run_q2_ref.py` | random 2-bit weights + bf16 A, CPU reference, adb round trip, error report |
| `vulkan_m1/hmx/run_q2_real.py` | same, but slices a real 987136-byte expert record from the phone's `experts_q2.bin` |

Build (unchanged, both verified working):
```
source /vol1/tensorfold/env.sh
cd /vol1/tensorfold/freya-tf/vulkan_m1/hmx && HMX_OUT_DIR=/vol1/tensorfold/freya-build/hmx sh build_skel_linux.sh
cd /vol1/tensorfold/freya-tf && VK_OUT_DIR=/vol1/tensorfold/freya-build sh vulkan_m1/build_android_lib.sh
```
Test binary:
```
$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android28-clang -O2 \
  vulkan_m1/hmx/test_hmx_q2.c -I vulkan_m1 -L /vol1/tensorfold/freya-build \
  -ltensorfold_vulkan -Wl,-rpath,'$ORIGIN' -o /vol1/tensorfold/freya-build/test_hmx_q2
```
Run: `ADB_VENDOR_KEYS=/vol1/tensorfold/keys/valhalla.adbkey python3 vulkan_m1/hmx/run_q2_ref.py <test_bin> <workdir> <M>`
(needs `LD_LIBRARY_PATH=/data/local/tmp/tf4 ADSP_LIBRARY_PATH="/data/local/tmp/tf4;/vendor/lib/rfsa/dsp/sdk;/vendor/lib/rfsa/adsp"` on the phone).

## Measured results (K=2048, N=512, bf16 A, fp32 CPU reference)

Random 2-bit weights, codebook {+1.0772, +3.9342, -1.0772, -3.9342}:

| M | max abs err | rel (max) | rel RMS | time |
|---|---|---|---|---|
| 1 | 0.5483 | 2.47e-3 | 1.72e-3 | — |
| 4 | 0.5684 | 2.33e-3 | 1.71e-3 | 6.99 ms/call |
| 8 | 0.5760 | 2.36e-3 | 1.73e-3 | — |
| 32 | 0.6334 | 2.30e-3 | 1.77e-3 | — |

Real expert 0 gate matrix from the phone's `experts_q2.bin` (M=4): max abs 0.5065,
rel 2.94e-3, rel RMS 1.76e-3. All < 1e-2. The residual is fp16 (HMX) + bf16 output
rounding: the fp16 codebook values are 1.0771484375 and 3.93359375 vs the fp32
1.0772001 / 3.9342000.

Note the time is dominated by the scalar C dequant loop (2x256x32 iterations per
tile, 4 tiles per matrix, ~65k scalar iterations per call). That is the obvious
thing to vectorize next; the HMX part itself is 2 x 32x32 matmuls per k-tile.

## Layout (bytes per tile)

- vk_engine source layout for one gate matrix (N=512, K=2048, 2-bit):
  `w_q2` = N rows x (K/16) uint32 = 512 x 128 x 4 = **262144 bytes**.
  Row-major; 16 weights per little-endian uint32, weight i at bits `2*(i%16)`.
  Codes: 0=+1.0772, 1=+3.9342, 2=-1.0772, 3=-3.9342 (mag from bit0, sign from bit1).
- HMX crouton tile (what `tf_hmx_pack_q2_from_vk` produces): **8192 bytes per 512x64 tile**
  = 64 n-rows x 128 bytes (32 uint32 = 512 codes) with the k-slice re-based per tile.
  Tiles are ordered n-tile outer, k-tile inner, matching `tf_hmx_q4_bytes` ordering.
  Matrix total = (N/64) * (K/512) * 8192 = 8 * 4 * 8192 = **262144 bytes** (no expansion).
- DSP dequant target in VTCM is the *same* 64 KB layout the Q4 path produces:
  half h (n-cols 32h..32h+31) at `vtcm_b + h*32768`, and inside a half vector
  index `16*t + j` (t = 32-k tile 0..15, j = k-pair 0..15) holds 32 n x 2 k fp16
  halfwords `[n0k0, n0k1, n1k0, n1k1, ...]`. So the Q4 HMX kernels
  (`hmx_mit_mpy_32x32`, `hmx_mit_deinterleave_32x64`, `hmx_mit_interleave_act_32xK`)
  are reused unchanged.
- VTCM budget: open_session requests 2 MiB. For M<=128, K=2048 (4 k-tiles),
  N=512: A tiles 4*4*32KB = 512KB, A tmp 32KB, B tile 64KB, scales 4KB,
  C hmx/tmp 8KB, acc 4*4KB = 16KB -> ~636KB used of 2 MiB. Room for ~3x this
  (e.g. bigger N or a second B tile buffer) but not for multiple layers' A at once.

## Not done (follow-ups)

1. **fp8 E4M3 per-16-block scale S is ignored** (`s_stride` = 3*65536 = 196608 B per
   expert record, one byte per 16-weight block per row). The shader does
   `dot = sum_k q2_val(w)*act`, then per 16-k block `acc = fma(dot_block, fp8_e4m3(S), acc)`,
   then `* gs`. For HMX the block scale has to be applied *inside* the DSP dequant:
   dequant the 2-bit code to fp16, then multiply by fp16(fp8_e4m3(S[row][k/16]))
   before writing the VTCM tile. That needs the S slice in VTCM (per 512x64 tile:
   64 rows x 32 blocks = 2048 bytes of fp8, plus 2KB of unpacked fp16 scales, or
   just convert on the fly with a small table). Cost is one extra HVX multiply per
   vector in the dequant loop; no change to the HMX kernels. Note the current scalar
   dequant does not carry S at all, so the S argument must be added to the IDL method
   (another sequence<octet>) and the host pack must copy the S slice per tile.
2. **gs (global float scale per projection)** is ignored. It is a per-expert scalar
   (gate/up/down); multiply on the host after the GEMM (bf16->fp32 * gs) or fold it
   into the A activation per expert (cheaper: A is reused for gate+up). No DSP change.
3. **Vectorize the dequant.** The scalar C loop is the bottleneck (~7 ms/call for
   M=4, 1.2 GFLOP/s effective). The HVX path is straightforward: load 128B (32 uint32),
   `vlut4` with a 4-entry fp16 table `{0x3c4f,0x43de,0xbc4f,0xc3de}` indexed by
   `(code<<14)`, then a 32x32 transpose into the tile layout. Even without
   transpose tricks, `vshuff`/`vdeal` sequences from the Q4 dequant can be adapted.
4. **Full MoE layer in VTCM.** For a real MoE layer you need gate+up (each N=512,
   K=2048) and down (N=2048, K=512) per selected expert, plus the fp8 S and gs.
   VTCM: one B tile (64KB) at a time, A tiles for the current M chunk (512KB at
   M=128, K=2048), C accumulators for gate+up (2 x 4KB per 32 rows), and a second
   A buffer for the down projection (N=2048 means 4 n-tiles, 4*4KB C per 32 rows).
   ~700KB-1MB fits, so a per-expert pipeline (stream expert weights from
   /data/local/tmp or a 4-8 MB rpcmem staging buffer, dequant, HMX, accumulate in
   VTCM, write out) fits in 2 MiB. The real integration point is the MoE prefill
   path in `vk_engine.zig` around the `moe_gate_up_silu_q2` dispatch; the expert
   cache already gives you `w_stride`-strided slot pointers to feed
   `tf_hmx_pack_q2_from_vk` (or a streaming variant that packs directly into an
   rpcmem tile ring).

## gemm_q2s: fp8 E4M3 per-16-block scales + global gs (commit c4fd06375, updated)

Method index 4, same args as gemm_q2 plus `in float gs`. Tile = **16,384 bytes**:

- bytes 0..8191: 2-bit weights in the **vlut4 layout**: per half h (n rows
  32h..32h+31), 32 groups g (each group = 16 k values, 8 k-pairs), 128 B at
  `h*4096 + g*128`. Halfword `2n+kk` holds the 8 codes for
  `k = 16*g + 2*kp + kk` (kp=0..7) at bits `2*kp`.
- bytes 8192..16383: fp16 scales (fp8 E4M3 decoded on the host), same h,g
  indexing: halfword `2n+kk` = scale of row n block g.
- Tile count = (N/64)*(K/512); total = 327,680 B for N=512, K=2048
  (2x the unscaled q2 stream: 8192 weight + 8192 fp16 scale per tile).
- DSP `hvx_dequant_q2_tile_to_vtcm_scaled_vec`: one 128-B vector load of codes,
  8 x (`vlut4` 4-entry fp16 table + qf16 vmpy by the scale vector) -> 8 VTCM
  vectors per group. HMX kernels unchanged. gs applied in the store
  (`hvx_store_rows_strided_scaled`).

Scalar fallback `hvx_dequant_q2_tile_to_vtcm_scaled` kept for reference.
Old `gemm_q2` (8192 B tiles, no scale, scalar dequant) is unchanged.

### Measured (S26 Ultra CDSP, K=2048 N=512, random fp8 S + gs=1.653)

| M | max rel | rel RMS | ms/call (vec) |
|---|---|---|---|
| 1 | 2.63e-3 | 1.85e-3 | 0.319 |
| 4 | 2.67e-3 | 1.75e-3 | 0.240 |
| 8 | 2.36e-3 | 1.70e-3 | 0.340 |
| 32 | 3.92e-3 | 1.83e-3 | 0.362 |
| 128 | 3.64e-3 | 1.76e-3 | 0.481 |

Scalar gemm_q2s was 54 ms/call at M=4; vectorized 0.24 ms -> ~230x.

## Fused MoE layer (moe_layer_q2s, method 5)

One FastRPC call per layer per token: 8 experts, gate -> up -> silu(g)*u ->
down -> sum_e w_e*y_e, all on the CDSP with a single HMX lock and one VTCM
layout. Prototype only — not wired into vk_engine.zig.

IDL:
```
AEEResult moe_layer_q2s(
    in sequence<unsigned short> A_fp16,   // 1 x K
    in sequence<octet> B_q2s,             // 8 experts, packed q2s tiles
    in sequence<float> gs,                // 24 = 8 x (gate, up, down)
    in sequence<float> weights,           // 8 router weights
    in long K, in long mi,
    rout sequence<unsigned short> OUT_fp16);
```

Blob layout: per expert `gate[mi x K] | up[mi x K] | down[K x mi]`, each matrix
in the gemm_q2s 16,384-byte tile format (8,192 B vlut4 weights + 8,192 B fp16
scales). Bytes for K=2048, mi=512: gate 524,288 + up 524,288 + down 524,288 =
1,572,864 per expert, **12,582,912 B total** (the 9,437,184 B figure is the raw
vk_engine layout — 262,144 w + 65,536 fp8 S per matrix; the DSP consumes the
q2s tiles, where scales are unpacked to fp16, so the blob is 12.6 MB).
FastRPC accepts it: one rpcmem_alloc(12,582,912) plus a single invoke with a
12.6 MB in-buffer works.

DSP: `hmx_prefill_moe_layer_q2s` — packs x once, then per expert
  moe_gemm_m1(gate) + moe_gemm_m1(up) (M=1 GEMM = 8 n-tiles x 4 k-tiles,
  dequant via `hvx_dequant_q2_tile_to_vtcm_scaled_vec`),
  silu(g)*u in fp32 (scalar, 512 values; local `moe_exp`, no libm on the CDSP),
  re-pack act into 32x512 tiles, moe_gemm_m1(down), accumulate w_e*y_e in fp32.
Scalar <-> VTCM goes through 128-B aligned HVX vector copies (`hvx_load_bytes`
/ `hvx_store_bytes`) because VTCM is HVX-access only; static .bss arrays in the
`-nostdlib` skel fault at load time. `expf` is also unavailable there (an
undefined `expf` makes the skel fail to open) — replaced by a 2^f polynomial.

Bridge: `tf_hmx_moe_layer_q2s_bytes`, `tf_hmx_pack_moe_layer_q2s`,
`tf_hmx_moe_layer_bf16` (bf16 in/out, gs/weights float arrays, method 5).
Test: `test_hmx_moe.c` + `run_moe_ref.py` (random 8 experts, fp8 S in
0..0x30 range, numpy fp32 reference).

### Measured (S26 Ultra CDSP, K=2048, mi=512, M=1)

| run | ms/layer | max rel err | rel RMS |
|---|---|---|---|
| 1 | 2.744 | 4.08e-3 | 2.17e-3 |
| 2 | 2.729 | 4.08e-3 | 2.17e-3 |
| 3 | 2.699 | 4.08e-3 | 2.17e-3 |

PASS (< 1e-2). Residual is fp16 HMX accumulation + fp16 act round-trip.

Extrapolation: 40 layers x 2.7 ms = **108 ms/token** for the MoE part alone,
vs the current GPU path's ~62 ms/token total decode (16 tok/s). So the fused
DSP layer is ~1.7x slower than the whole GPU decode. It is memory-bound:
12.58 MB of weights read per token at 2.7 ms = 4.7 GB/s, i.e. the DSP is
already at its DDR streaming limit and cannot win by compute changes — a win
would need smaller packed weights (fp8 scales kept compressed instead of
unpacked to fp16 halves the blob) or fewer expert bytes per token.

## Profiling the 2.7 ms + fp8-scale compressed tile (commit on freya/s26u-tricks)

Host-timed microbench (method 7 `moe_bench`, bridge `tf_hmx_moe_bench`) splits
the layer into its pieces. 10 iters/op, FastRPC round trip included (overhead
0.04 ms). K=2048, mi=512, 8 experts, 384 tiles of 16,384 B (12.58 MB blob):

| op | ms | what |
|---|---|---|
| raw read (hvx_sum_blob, 12.58 MB) | 0.87-0.91 | ~14 GB/s DDR streaming (not 4.7 GB/s) |
| dequant-only, all 384 tiles, no prefetch | 5.5-5.9 | DDR latency bound (single tile at a time) |
| dequant-only with l2fetch prefetch | 1.04-1.09 | 5x faster: prefetch hides the latency |
| HMX mpy only (2 x 16 sub-k per tile, 384x) | 0.10-0.13 | HMX is essentially free |
| one 512x2048 matrix (32 tiles deq+mpy) | 0.09-0.12 | 0.10 ms, not 0.24 ms (warm VTCM) |
| per-tile body (pf + deq + 2 mpy + deint + add) x384 | 1.33-1.35 | full inner loop |
| epilogue (silu x8 + wsum x8 + pack x8 + final) | 0.74-0.77 | silu 0.39, wsum 0.31, pack 0.08, final 0.03 |
| full layer | 2.6-2.9 | = 1.35 tile body + 0.74 epilogue + ~0.5 act pack/gemm call/first-tile |

So of the 2.7 ms: ~50% is the dequant+HMX per-tile loop (of which dequant
with prefetch ~1.07 ms, HMX ~0.12 ms), ~28% is the scalar epilogue
(silu(g)*u and weighted sum in fp32 C loops), the rest is activation packing,
per-call setup and FastRPC. Memory is NOT the limit: raw read of 12.58 MB is
0.87 ms (14 GB/s), and the layer's own prefetch hides most of the rest.
Biggest remaining wins: (1) vectorize silu and weighted-sum (0.70 ms of
scalar fp32 work, HVX can do ~10x), (2) fewer dequant ops per tile (the
vlut4 path is ~1.07 ms for 384 tiles = 2.8 us/tile; each tile does 64
vlut4 + 64 qf16 vmpy + 64 vmem stores per half, 128 of each).

### fp8-scale compressed tile (10,240 B)

Tile = 8192 B weights (same vlut4 layout) + 2048 B fp8 E4M3 scales, one byte
per (row, g block): index inside tile `8192 + h*1024 + g*32 + n`.
Per matrix 32 tiles = 327,680 B; per expert 983,040 B; 8 experts = 7,864,320 B
(vs 12,582,912). Packed by `tf_hmx_pack_moe_layer_q2f8` / `pack_q2f8_into`.
DSP decode is fully vectorized (`hvx_fp8_decode_64uh`): 64 scales at a time
with HVX arithmetic (e=(c>>3)&15, m=c&7, sign=(c&128)<<8; e>0 -> sign|((e+8)<<10)|(m<<7);
e=0 -> fp16(m)*2^-9 with sign), then duplicated per k-pair with
`vshuff(s,s,-2)`. Verified bit-exact vs the host `tf_fp8_e4m3_to_fp16` for all
256 byte values. A scalar 256-entry LUT gather was tried first: 12.5 ms for
all tiles (DDR latency per lookup) vs 1.15 ms vectorized.

Measured (mode 1 = fp8 tiles):
- 2.52-2.85 ms/layer (vs 2.59-2.87 for mode 0) — no faster: the blob is 37%
  smaller (raw read 0.59 vs 0.87 ms) but the fp8 decode adds ~0.07 ms to the
  tile body (1.39 vs 1.35 ms) so the two cancel.
- accuracy identical to mode 0: max rel 4.08e-3, rel RMS 2.17e-3 (PASS).

IDL: method 6 `moe_bench` (microbench), method 7 `moe_layer_x`
(mode 0/1 + optional PROF out). `moe_layer_q2s` (method 5) is unchanged and
still calls the same code with mode 0.

## M>1 batched fused layer (moe_layer_m, method 8) + faster dequant

Status: numerically verified on the S26 Ultra CDSP (Hexagon v81), 2026-12-29.
M=1 is still the slow case (weights read once per token); the batched layer is
where HMX wins: one weight pass per chunk of up to 128 tokens.

### IDL / bridge / test

| file | change |
|---|---|
| `vulkan_m1/hmx/hmx_prefill.idl` | method 8 `moe_layer_m(A_fp16[M*K], B_q2s, gs[24], weights[M*8], K, mi, M, mode, do_prof, PROF[8], OUT_fp16[M*K])` |
| `vulkan_m1/hmx/hmx_prefill_dsp.c` | `hmx_prefill_moe_layer_m`, `moe_gemm_mb`, `moe_pack_act_mb`, `hmx_mit_interleave_act_32xK_strided`, `hvx_dequant_q2_tile_to_vtcm_scaled_vec2` |
| `vulkan_m1/vk_hmx_bridge.c/.h` | `tf_hmx_moe_layer_m` (bf16 in/out, NEON bf16<->fp16 row converts, method 8) |
| `vulkan_m1/hmx/test_hmx_moe_m.c` | standalone on-phone test binary |
| `vulkan_m1/hmx/run_moe_m_ref.py` | numpy fp32 reference, softmax router weights, adb round trip |

Usage: `run_moe_m_ref.py <test_bin> <workdir> [K] [mi] [M] [mode] [do_prof]`
`mode` 0 = 16384 B fp16-scale tiles, 1 = 10240 B fp8 tiles, 3 = legacy vec
dequant (A/B). `test_hmx_moe` (M=1) gained bench ops 20/21/22 (vec2 dequant
with/without prefetch, vec2 tile body).

### Batched layer design

- Weights (12.58 MB blob for K=2048, mi=512) are streamed ONCE per chunk;
  a chunk is the largest multiple of 32 rows (<=128) whose VTCM layout fits
  the 2 MiB budget. For M=128, K=2048 that is 128 rows in one pass:
  A tiles (K) 4x4x32KB = 512 KB, act tiles (mi) 1x4x32KB = 128 KB, B 64 KB,
  scales 4 KB, C hmx/tmp 12 KB, acc 16 KB, g/u 2x128KB fp16, out_f 128x2048
  fp32 = 1 MB. The 32 KB staging buffer of the M=1 pack was removed
  (`hmx_mit_interleave_act_32xK_strided` reads strided rows directly) so
  128 rows fit without spilling.
- The down-projection gs and the per-token router weight are folded into the
  activation before the down GEMM (`moe_scale_rows_vtcm`): rows*mi multiplies
  instead of the rows*K fp32 weighted sum per expert.
- silu epilogue interleaves two 64-value chunks so the poly + 2 Newton
  reciprocal chains overlap.
- dequant vec2 (`hvx_dequant_q2_tile_to_vtcm_scaled_vec2`): plain `vmpy_hf`
  instead of `vqf16 vmpy + vconv` (one less op per vector), all 7 kp shifts
  independent (`vasl(t, 2*i)`), two groups in flight. Bit-identical output;
  dequant-only (384 tiles, prefetched) 1.11 -> 0.94 ms; M=1 layer 2.22 -> 1.96 ms.

### Measured (S26 Ultra CDSP, K=2048, mi=512, 8 experts, numpy fp32 ref)

Host-timed per layer (50 iters, FastRPC round trip included), mode 0:

| M | ms/layer | ms/token | max rel | rel RMS | DSP internal total |
|---|---|---|---|---|---|
| 1 | 1.86-1.96 | 1.86-1.96 | 4.08e-3 | 2.17e-3 | 1.48 |
| 8 | 1.99-2.01 | 0.249 | 2.74e-3 | 2.09e-3 | 1.48 |
| 32 | 2.25-2.29 | 0.070 | 4.08e-3 | 2.03e-3 | 1.71 |
| 64 | 2.76-2.92 | 0.043-0.046 | 2.70e-3 | 2.07e-3 | 2.10 |
| 128 | 3.80-4.04 | 0.030-0.032 | 3.33e-3 | 2.06e-3 | 2.98 |

mode 1 (fp8 10240 B tiles) is 1-8% faster, more at small M (M=8: 1.88 vs
2.00 ms, M=32: 2.13 vs 2.29, M=64: 2.66 vs 2.76, M=128: 3.76 vs 3.80), same
accuracy: 0.0665 ms/token at M=32, 0.0416 at M=64, 0.0294 at M=128.

DSP-internal breakdown at M=128 (qtimer, ms): pack_a 0.07, gate 0.74, up 0.73,
silu+scale 0.42, pack_act 0.02, down 0.99, final 0.02 -> 2.98 ms. The host
timing adds ~1 ms for bf16<->fp16 conversion of 128x2048 and the rpcmem copy.
gate/up/down are dequant-bound: 384 tiles x ~2.5 us (dequant + 2x hmx per
32-row m-tile; at M=128 each B tile is reused by 4 m-tiles so the HMX part is
~4x the M=1 one: gate 0.74 vs 0.48).

Extrapolation: 40 layers x 0.030 ms/token = **1.2 ms/token** for the MoE part
at M=128 vs ~62 ms/token for the whole GPU decode, i.e. the prefill MoE is
~50x cheaper per token than the M=1 DSP path. For M=8: 40 x 0.249 = 10 ms/token.

### Remaining / not done

1. Not wired into vk_engine.zig: the prefill path still uses the GPU
   `moe_gate_up_silu_q2_mb` shaders. Wiring needs the expert-cache slot
   pointers packed into the q2s blob (or a streaming packer) and the router
   weights laid out M x 8.
2. The host-side bf16<->fp16 conversion + rpcmem copy costs ~1 ms at M=128
   (~25% of the call). Feeding fp16 activations directly or converting on the
   DSP (fp16 in the IDL) would remove it.
3. Dequant is still ~2.5 us/tile (0.94 ms for 384 tiles). At M>=64 the HMX
   part is ~4x per tile, so the tile body is ~1.3-1.5 ms of the 3.0 ms.
   A second B tile buffer (double-buffered dequant/HMX overlap) does NOT fit
   at M=128: the layout is 2,094,304 of 2,097,152 B (only 2.8 KB spare). It
   would need a smaller out_f (accumulate per n-tile into fp16 or stream the
   output) or chunk=64 (then out_f is 512 KB and 2x64 KB B fits).
4. M > 128 loops over 128-row chunks inside the DSP (correct but re-reads the
   blob per chunk); a single 128-row chunk is the intended prefill size.

### Wired into vk_engine.zig: TF_VK_HMX_MOE=1 (method 9 moe_expert_m)

Status: wired and runs end to end (builds clean, no NaN, per-layer hash equals
the GPU path at L0 with chunk=32); **measured slower than the GPU MB path**,
so it stays behind the flag (default off).

- IDL method 9 `moe_expert_m(A_fp16, B_q2s, gs[3], weights[M], K, mi, M, mode,
  do_prof, PROF, OUT)` = `moe_layer_m_core(n_exp=1, wstride=1)`: one expert's
  gate/up/down, router weight folded per row (`OUT[m] = w[m] * MoE_e(A[m])`).
- `vk_hmx_bridge`: `tf_hmx_alloc_moe_expert_blob` (1,572,864 B rpcmem),
  `tf_hmx_pack_moe_expert_q2s_into` (one slot's gate/up/down -> q2s tiles),
  `tf_hmx_moe_expert_m` (method 9).
- `vk_engine.zig`: in the chunked-prefill Phase C, when `ck.hmx_moe_on`
  (TF_VK_HMX_MOE=1 + TF_VK_HMX_PREFILL=1 + PREFILL_CHUNK + PREFILL_MOE_MB +
  hc_mb_on), iterate `order[0..n_u]` (the chunk's expert union), gather that
  expert's rows from `b_moe_x_mb` (pairs_u32: tok, tok*tk+slot), pack the
  slot's weights into the blob, call `tf_hmx_moe_expert_m` with weight 1.0
  (the GPU combine_mb applies the router weight), scatter into `b_moe_ys_mb`,
  then run shared MLP + combine_mb + writeback as usual. The GPU mb shaders
  are skipped for that layer.
- fp16 saturation (+-65504) added to the DSP silu/scale/final conversions:
  bf16-range activations overflowed fp16 and produced inf at L37 in one run.

Measured (essay.json, 63 prompt tokens, 31 units, chunk=1024):
  GPU path: prefill 2,226 ms (28.3 t/s), c_moe routed 5 ms, rest 119 ms.
  HMX path: prefill 8,715 ms (7.2 t/s), c_moe 6,726 ms of which
            pack_ms 4,396 + method 9 calls 2,250 (3,060 calls = ~0.73 ms/call).
The GPU routed MoE is only ~5 ms of the whole 2.2 s prefill (0.2%): the
chunked prefill is dominated by expert UFS loads (b_io ~1.4 s), attention
HMX (a2 0.2 s) and A1/A3/A4/A5. Packing one 1.57 MB expert blob on the
phone CPU costs ~1.4 ms (host: 0.55 ms after the L1-staged packer), and a
chunk hits ~100-130 experts per layer x 40 layers, so the per-expert pack
(1.57 MB x ~3,000 = 4.7 GB per chunk) swamps the 5 ms of GPU MoE work.

Remaining:
- The MoE is not where the prefill time is; wiring HMX MoE cannot help until
  packing is avoided (pack the q2s blob once per cache slot on load and keep
  it in the slot, or have the DSP read the vk slot layout directly). With
  per-slot packed blobs the method-9 calls would be ~2.2 s / 40 layers... i.e.
  still 2.2 s vs 5 ms GPU because each expert is called with M = counts[e]
  ~ 2-20 rows and the 1.57 MB blob is read per call. Only large-M experts
  (M=128 -> 3.8 ms/layer for 8 experts) win; with 100+ experts/layer at
  M~5 the DSP path is ~100x the GPU work.
- A batched-per-expert GPU-equivalent schedule (group tokens per expert,
  M = counts[e]) on HMX needs the blob resident per expert (cache slot) and
  only pays off when the cache holds most of the 256 experts (3072 MB cache
  = 3276 slots, 1.57 MB x 256 x 40 layers = 16 GB, so a layer's 256 experts
  do fit, but packing them per chunk is the cost).

## Steps 2+3: pack once per cache slot + fp16 in/out (commits fcb243531, d25ab9806)

Status: implemented, builds clean (freya-build08 11:16), host p550 gate off is
bit-identical to the pre-change build (logits_sha b022552d0bc121f9 both).
**Phone re-measurement pending** (phone off the LAN since ~10:45 EST).

Step 2 — pack once per cache slot (vk_engine.zig):
- ChunkPrefill gains hmx_moe_slot_blob[full_slots] (rpcmem pointer per cache
  slot), hmx_moe_slot_key[full_slots] (the slot's slot_key when it was packed)
  and hmx_moe_slot_use[full_slots] (LRU tick).
- In the TF_VK_HMX_MOE loop: if slot_blob[sl] is non-null and
  slot_key_at_pack[sl] == ec.slot_key[sl] the blob is reused (no pack). If the
  slot was reloaded with another expert the stale blob is freed and repacked.
- New slots are packed lazily on first use into a fresh 1,572,864 B rpcmem blob.
- Cap: TF_VK_HMX_MOE_PACK_MAX (default 512 slots). At the cap the least
  recently used packed slot is freed (LRU) and repacked on demand. 512 slots =
  768 MB of rpcmem; 0 disables the cache (old per-chunk pack). All blobs are
  freed at VkQwen4Engine.deinit.
- VK_HMX_MOE_CHUNK/VK_HMX_MOE_STAT now also print packs=, slots= (live packed
  slots), evicts=.

Step 3 — fp16 in/out (no host bf16<->fp16 pass, no VkBuf staging):
- vk_hmx_bridge.c: new tf_hmx_moe_expert_m_inplace(B, gs, weights, K, mi, M, mode)
  invokes method 9 on the bridge's persistent rpcmem buffers; the caller fills
  tf_hmx_moe_a_ptr() (fp16) and reads tf_hmx_moe_o_ptr() (fp16).
  tf_hmx_moe_expert_m (bf16 in/out) kept unchanged for other callers.
- vk_engine.zig: the gather loop converts bf16->fp16 (saturating at +-65504)
  straight from b_moe_x_mb into the DSP input buffer, and the scatter converts
  the DSP fp16 output to bf16 straight into b_moe_ys_mb. This removes the
  bf16->fp16 pass over the staged rows, the fp16->bf16 pass over the output and
  the two VkBuf copies. bf16ToF16Row/f16ToBf16Row are 8-wide vector loops,
  checked against the scalar bridge conversions on 20.6 M random values (0
  mismatches).
- No DSP/IDL change: the skel is unchanged.

Memory: 1.57 MB per packed slot; default cap 512 = 768 MB (rpcmem/ION).
Pack cost per blob is the same (~0.55-0.94 ms), so the p2200 saving is roughly
(min(distinct slots used, 512+evictions) x 0.6 ms) vs the old ~22,448 packs.

### Phone measurement at pack cap 512 (s23-p2200-on, 11:22 EST, same env as s1-p2200-on)

`VK_PREFILL_HMX_MOE on: ... pack_cap=512 slots (max 768 MB)`

| run | prefill_ms | c_moe routed | calls | pack_ms | packs | evicts |
|---|---|---|---|---|---|---|
| GPU (s1-p2200-off) | 20,079 | 141 | - | - | - | - |
| HMX pre-change (s1-p2200-on) | 56,183 | 13,525 | 22,448 | 20,920 (8,213+7,540+5,267) | 22,448 | - |
| HMX pack-once, cap 512 | 58,590 | 9,142 (last chunk) | 22,448 | 21,135 (8,162+7,654+5,319) | 20,926 | 11,108 |

At cap 512 the LRU cache thrashes: p2200 touches more than 512 distinct slots
(prefill_expert_loads=15,859), so 20,926 packs happen anyway -> pack_ms is
unchanged (~21 s). The fp16 in/out path (step 3) cut the per-call host cost:
last chunk c_moe routed 9,142 ms with pack 5,319 -> calls-only 3,823 ms for
22,448 calls = 0.17 ms/call, vs 0.27 ms/call before (step 3 saves ~2.2 s).
The pack-once win only shows with a cap above the prompt's distinct-slot count
(TF_VK_HMX_MOE_PACK_MAX=2048 = 3 GB rpcmem); that run was queued when the phone
went offline (TCP 5555 refused, adbd not listening after the coffee-shop trip).
