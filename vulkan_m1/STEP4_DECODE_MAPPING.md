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
