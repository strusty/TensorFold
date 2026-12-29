# 128k QSA port — state note (for whoever picks this up)

Worktree: /vol1/tensorfold/freya-128k (branch freya/s26u-128k), base 06d26a84e.
Reference: PLAN-S26U.md §12 (algorithm, weights, work list a–f).
Reference implementation: zig/kernels/vulkan/qwen4_qsa.comp, zig/src/families/qwen4/{vulkan_qsa.zig, attention_plan.zig, cuda_attention.zig}.

## What exists (committed)

- `vulkan_m1/shaders/qsa_idx_prep.comp` (commit 51cc5f9a3): indexer prep for ONE token.
  - input: the 640-row index_qk_proj output for the token (bf16, 4 query heads of 128 then the key of 128)
  - computes: RMSNorm (× q_layernorm gamma) + partial RoPE (first 64 dims, halves layout) for the 4 index query heads → IQ [4×128]; copies the raw key → IK [max_ctx × 128]
  - dispatch (1,1,1) × 128 threads; push constants: pos, rd=64, iqk_stride, iqk_off, iq_out, eps, log2base
  - NOT yet compiled/tested (glslc) and NOT wired into vk_engine.zig.

## What remains (in order)

1. **Pool shader** (`qsa_idx_pool.comp`): per completed block of 4 tokens: mean of 4 raw index keys (round bf16), RMSNorm × k_layernorm, RoPE at block's first position → pooled key [128] per block (block index = pos/4). Below 2,052 tokens this is computed but not used.
2. **Score + select** (`qsa_idx_score.comp` / `qsa_idx_select.comp`): when completed blocks > 512: score(block) = Σ over 4 heads max(q_h·pooled, 0)/sqrt(128); select top-512 (ties: earlier block); keep in position order; append tokens of the unfinished last block. Reference: the radix select in qwen4_qsa.comp fits one workgroup.
3. **Attention id-list**: `qsa_attn.comp` / `qsa_attn_mb.comp` take a list of ≤2,051 token ids instead of the dense 0..ntok range (gather K/V by id). Above 2,052 tokens use it; below, dense path must be bit-identical (fingerprint oracle: short 9fac8cb2aa258ae5, essay 5294b3ed7cc30ca2).
4. **Engine wiring** (vk_engine.zig):
   - load the 33 indexer tensors (11 sites: layers 3,7,...,39 + mtp.layers.0; each index_qk_proj.weight [640,2048] BF16, k_layernorm.weight [128], q_layernorm.weight [128]); 29 MB BF16
   - add the 640-row projection per attention site per token (decode, m2, mb, NPU prefill path)
   - per-site buffers: raw index keys (only unfinished block needed after pooling), pooled keys (64 B per token per site: 92 MB at 131,072)
   - new pipes: 57 of 64 entries used (raise MAX_PIPES if needed)
   - snapshots/prefix reuse (~3960-4095) must save/restore index keys and pools
   - raise the 16,384 cap (vk_android_chat.zig line ~157: @min(4096, parsed)) and app budgets (EngineSetup.java MAX_CTX=4096)
5. **KV memory**: 22 KB/token; fits to ~32k beside a 3 GB expert cache on the 12 GB phone; beyond → storage (phase 2).

## Notes from the first attempt (failed to reasoning-budget truncation, not to a technical block)

- Design was declared clear at 23:36 after reading the engine wiring points: MTP sets creation, LayerSets fields, host tooling (lavapipe) exists but no host test harness path was confirmed.
- It was investigating: q4_gemv/q4_gemv_m2/q4_gemv_sn_m2 shader structure (for the projection gemv), q4_gemv_sn_mb.comp, hc_up_mix_q4_m2/mb.comp, tf_hmx_pack_q4_from_vk / tf_hmx_gemm_q4_bf16 (the HMX path), cuda_attention.zig lines 120-330, inverseFrequencies.
- Its qsa_attn.comp/qsa_attn_mb.comp copies in scratch were identical to the tree (md5 aed14fe5…/9719b72f…), so no changes there.
- LESSON: keep deliberation short, write code early, commit often. Don't re-read the whole engine.
