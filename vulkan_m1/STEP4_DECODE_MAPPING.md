# Step 4 — decode (M=1) pipe -> dispatch mapping and shared-expert HMX prototype

## Pipe -> dispatch mapping (verified in vk_engine.zig, recordFront ~5110-5200, recordMoe ~5192-5215)

Model: D=2048, S=4 (W=8192), LR=256, MI=512, CH=8192, VW=4096, VH=32, NQ=16, NKV=2, HD=256.

| dump pipe | gx | dispatch site | what it is |
|---|---|---|---|
| 29 Q4_GEMV | 2 | recordFront: gdn qkv/z/b/a (4 nb dispatches, one barrier) | GDN q/z/b/a projections; group is labelled by the last one (a: VH=32 -> gx=2) |
| 29 Q4_GEMV | 128 | recordFront: PLE key (W=8192 -> gx 512) + PLE val (D=2048 -> gx 128) | PLE kv projection, layer 1 only |
| 29 Q4_GEMV | 16 | recordFront: final_down | final HC down (LR=256) |
| 29 Q4_GEMV | 15520 | step(): s_lm_head | LM head (VOCAB=248320) |
| 30 Q4_GEMV_SN | 512 | recordFront: wout (linear) / o_proj (qsa) | attention output projection |
| 30 Q4_GEMV_SN | 128 | recordFront: qsa q (29:512) + k (30:128) + v (30:128), one barrier group | full-attn q/k/v projections (10 layers) |
| 30 Q4_GEMV_SN | 512 | recordMoe: ls.s_sh_down | **shared-expert down** (D=2048, K=MI=512) |
| 35 SHARED_GUA_Q4 | 64 | recordMoe: ls.s_sh_gua | **shared-expert gate+up+SwiGLU fused** (MI=512, K=D=2048) |
| 45/46 MOE_*_MB | - | recordMoeMb | routed experts (mb path) |
| 37 HC_UP_MIX_Q4 | 512 | recordFront | attn/mlp HC up-mix (x2/layer) |
| 2 BF16_GEMV | 4 | recordFront | attn/mlp HC inject (x2/layer) |
| 0 HC_WB_NORM | 1 | recordFront | attn_norm + mlp_wbnorm |
| 5 GDN_RECUR | 32 | recordFront | GDN recurrence |
| 16 ROUTER_LOGITS | 129 | recordFront | router logits |
| 11 MOE_COMBINE | 16 | recordMoe | routed+shared combine |

NOTE on the dump: TF_VK_GPU_OPS records ONE timestamped dispatch group per barrier, labelled
with the *last* pipe id in the group. So e.g. the 30:512 rows are the pair
[MOE_NVFP4 down + shared-down] for recordMoe and [wout] for recordFront; and the 35:64 rows
are [MOE_GATE_UP_SILU + SHARED_GUA_Q4]. The shared-expert share below is read from the
individual dispatch code, not from the label alone.

### Per-token GPU ms from .ops_m1.txt (128 MTP=1 tokens, 609 dispatch groups/token, mean 48.4 ms)

- GDN qkv/z/b/a (Q4_GEMV 29:2) 10.45 ms (21.6%)
- routed gus + shared gate/up (group 35:64) 6.85 ms (14.2%)
- HC inject bf16 (2:4) 5.88 ms (12.2%)
- LM head (29:15520) 5.56 ms (11.5%)
- wout/o_proj (30:512) 3.68 ms (7.6%)
- norms (0:1) 2.91 ms (6.0%)
- routed down + shared down (group 30:512) 2.88 ms (6.0%)
- GDN recur 2.75 ms (5.7%); qsa k+v 2.54 ms (5.2%); HC up 1.93 (4.0%); router 1.79 (3.7%)

So the shared expert is the 35:64 group (6.85 ms, of which SHARED_GUA_Q4 is the dominant
half) plus the shared-down inside the 2.88 ms group; together roughly 6-7 ms/token, ~13-14%.

## Shared expert on HMX at M=1 (TF_VK_HMX_SHARED=1)

Packed once at load (tf_hmx_pack_q4_from_vk, 40 layers x {gate 512x2048, up 512x2048,
down 2048x512} = 40 x 3 x 655,360 B = 78.6 MB rpcmem). Per decode token, per layer:
tf_hmx_gemm_q4_bf16(b_mixed -> gate), (b_mixed -> up), host SwiGLU (512 elems, exact
bf16-rounding match of shared_gate_up_act_q4.comp), (act -> down) into b_mlp_out.
The GPU SHARED_GUA_Q4 and shared-down Q4_GEMV_SN dispatches are skipped for that layer.
VK_HMX_SHARED_PACK / VK_HMX_SHARED_STAT print pack and per-token HMX time.

Measured numbers: see the run log (pending phone; adb port closed at time of writing).

## Status of the phone measurement (2026-12-29 ~11:55 EST)

PENDING — the phone answered ICMP on 192.168.1.221 but TCP 5555 refused on ~15 attempts
and a /24 scan (also 172.16.2/24, 192.168.0/2), i.e. adb-over-Wi-Fi was lost (phone
reboot). Re-arm from Valhalla with a cable: `ssh sysadmin@100.113.225.66 "~/tensorfold-adb/adb tcpip 5555"`,
then run:

    /vol1/tensorfold/freya-decode/vulkan_m1/step4_shared_bench.sh s4-shared essay.json 64

which pushes the build in /vol1/tensorfold/freya-build-decode (contains TF_VK_HMX_SHARED)
to /data/local/tmp/tfdec and runs the same prompt twice (GPU shared expert, then
TF_VK_HMX_SHARED=1, MTP off), printing VK_CHAT_DONE ms/token + logits_sha and
VK_HMX_SHARED_STAT ms_per_token.

Expected order of magnitude (bandwidth argument, to be confirmed): shared expert is
3 x 655,360 B = 1.97 MB per layer per token = 78.6 MB/token for 40 layers. The GPU
SHARED_GUA_Q4 + shared-down cost ~6-7 ms/token (13-14% of the 48.4 ms/token GPU total);
78.6 MB at the CDSP observed ~14 GB/s streaming is ~5.6 ms/token before per-call
overhead (120 calls/token). So HMX is expected to be at best a small win at M=1 — the
shared expert is bandwidth-bound on both engines. Accuracy: HMX is fp16 internally vs
bf16 on GPU, so logits_sha will differ slightly (~1e-3 rel, cf. Q2_HMX_NOTE.md).

## GDN q/z/b/a fusion (2026-12-29, TF_VK_GDN_FUSED, default on; =0 for the old 4-dispatch path)

What changed: `shaders/gdn_q4_fused.comp` + `VK_PIPE_GDN_FUSED` (66) in vk_engine.zig.
One dispatch (gx=(CH+VW+2*VH+15)/16 = 772 for D=2048/CH=8192/VW=4096/VH=32) replaces the
four Q4_GEMV dispatches for qkv/z/b/a. 14 bindings: X, then {W,S,B} x 4 matrices, then Y
(b_gdn_in).  Each 16-column workgroup is inside one matrix (CH=8192, VW=4096, VH=32 are
16-aligned); push constant carries k, total, n_qkv, n_z, n_b. Math is q4_gemv.comp verbatim
(same 16-lane sub-warp, same dot8_q4/xor_reduce16/bf16 store) -> bit-identical output.

Ops dump attribution (essay, 32 tok, MTP=0, 16 decode tokens, last 640 submits = 16 tok x 40
layers, GPU ms/token):

| group | off | on | delta |
|---|---|---|---|
| GDN qkv/z/b/a (29:2 -> 66:772) | 10.28 | 8.08 | -2.20 ms/tok (-21%) |
| total decode GPU | 47.20 | 45.18 | -2.02 ms/tok |

So the fusion removes 2.2 ms/token of GPU time (~4.7% of decode GPU, ~21% of the GDN group).
Per-dispatch the group went 351 us/dispatch x4 to 276 us for the single fused dispatch:
the 4 tiny gemvs were paying a ~75 us fixed cost each; the fused one still has one.

End-to-end on the phone (essay, 32 tok, MTP=0, 6 runs): decode_ms off 2884/2909/3344/
3003/4104/4022/3843 vs on 2862/3389/2921/2856/4077/4121/4152 -- phone thermal noise
(7.5-10.9 tok/s) swamps the ~2 ms/token GPU gain, so decode_ms is NOT a reliable signal
here. logits_sha is identical in every run: 7505188e2b9a97d4 (32 tok) and
22f9e48a2e0d53ea (64 tok), so the fused math is bit-exact.

## HC norm + inject fusion (2026-12-29, TF_VK_HC_FUSED, default on; =0 for the old two dispatches)

What changed: `shaders/hc_norm_inj.comp` + `VK_PIPE_HC_NORM_INJ` (67) in vk_engine.zig/vk_layer0.h.
One dispatch (1 WG, 256 threads) per HC site replaces `HC_WB_NORM` (hc_wb_norm.comp, 1 WG 256 thr,
16 block barriers) followed by `BF16_GEMV` act_mode=2 (bf16_gemv.comp, S WGs of 32 thr). That is
2 dispatches -> 1 for attn and mlp in every layer: 78 -> 39 dispatches/token (the norm/inject pair).
The same workgroup does the norm for all S streams, then one warp per output column runs the
bf16_gemv loop (same k0/k1 pair, same xor_reduce32, 4x unrolled loads, same accumulation order
g=0..G-1, same act), reading b_normed from shared -> bit-identical b_normed and b_inj.
M=1 path only (hc_fused requires !want_mtp, S<=8, D%256==0); MTP/M2 paths keep the old pipes.

Ops dump attribution (essay, 32 tok, MTP=0, last 31 decode tokens, GPU ms/token):

| group | off | on | delta |
|---|---|---|---|
| HC norm (0:1) | 3.02 | (in fused) | |
| HC inject (2:4) | 6.03 | (in fused) | |
| fused norm+inject (67:1) | - | 4.97 | |
| norm+inject total | 9.05 | 4.97 | -4.08 ms/tok (-45%) |
| total decode GPU | 47.75 | 45.06 | -2.69 ms/tok |

Per dispatch: norm 38.0 us + inject-in-group 74.0 us -> fused 63.8 us (p10 57.6, p90 65.6).
The off dump 74 us pipe-2 group also carries attn_down/mlp_down (barrier-group label), so the
fused build shows the down GEMV as its own 30:64 group at 25.0 us; the -2.69 ms/tok total is the
honest number. Bit-exact: logits_sha 7505188e2b9a97d4 (32 tok) and 22f9e48a2e0d53ea (64 tok) with
TF_VK_HC_FUSED=0 and default on.

Tried and rejected: one warp per stream for the norm (shuffle-only reduction, no barriers) ->
88.9 us, worse than the 256-thread version; the inject's 4x unrolled load loop is kept.

## Next targets (GPU ms/token, MTP=0, 32-tok ops dump, off-build)

- shared expert gate/up (35:64, 7.09) + shared down inside 30:512 (~3 ms of 6.48)
- LM head (29:15520, 5.60) -- one dispatch, pure bandwidth
- HC inject bf16 (2:4, 5.79) and HC_WB_NORM (0:1, 2.88) -- both 78 dispatches/token
- q/k/v + wout/o_proj (30:512, 6.48 incl. shared down) and qsa k+v (30:128, 2.50)
- GDN front/recur (5:32, 2.69) and router (16:129, 0.91)
