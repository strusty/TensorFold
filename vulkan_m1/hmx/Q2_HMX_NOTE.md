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
