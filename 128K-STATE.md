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


## Progress 12-29 (second attempt)

Committed (branch freya/s26u-128k, HEAD after this note):
- 1f743e971: qsa_idx_prep.comp compiled clean (glslc + spirv-val); added qsa_idx_pool.comp (per completed block:
  mean of 4 raw index keys rounded bf16, RMSNorm x (1 + k_layernorm gamma), partial RoPE at block first position),
  qsa_idx_score.comp (one workgroup per block, 4 heads, max(dot,0) sum / sqrt(128)), qsa_idx_select.comp
  (4-byte radix select, one workgroup, top-512 ties earlier, position order, unfinished last block tokens appended).
  Bindings: prep 4 (Iqk/QNorm/Iq/IK); pool 3 (IK/KNorm/POOL); score 3 (IQ/POOL/SC); select 2 (SC/IDS).
  Push constants as written in each shader; select needs complete>512 (caller decides).
- e43c5ff91: qsa_attn.comp + qsa_attn_mb.comp take binding 5 IDS[] (uint) and pc.sparse/pc.nids (attn: pc bytes 28;
  mb: 40). sparse=0 keeps the exact dense code path.
- 2bfd8e545: vk_engine.zig: b_qsa_ids (2052*4) bound at slot 5 on all 6 attn set creations; PcQsaAttn/PcQsaAttnMb gained
  sparse/nids (default 0); spv() binding/pc counts updated (6,28)/(6,40). Builds; phone A/B vs base 6ace8210b:
  short 3e59ac5d86f4a2d2, essay 48206c7949a57d14, p550 6e313fb24b7f6716 — identical for both builds, same hits/misses.

## Remaining
- indexer tensor loading in vk_engine.zig (33 tensors; 640-row proj per site per token: decode, m2, mb, HMX prefill)
- per-site raw index key buffer (only unfinished block) + pooled keys [max_ctx/4 * 128] per site
- dispatch prep -> pool -> score -> select when complete blocks > 512, else dense
- snapshots/prefix reuse of index keys/pools; MAX_CTX raise (stepped_ids 4096, vk_android_chat cap 4096, app budgets)

## Notes from the first attempt (failed to reasoning-budget truncation, not to a technical block)

- Design was declared clear at 23:36 after reading the engine wiring points: MTP sets creation, LayerSets fields, host tooling (lavapipe) exists but no host test harness path was confirmed.
- It was investigating: q4_gemv/q4_gemv_m2/q4_gemv_sn_m2 shader structure (for the projection gemv), q4_gemv_sn_mb.comp, hc_up_mix_q4_m2/mb.comp, tf_hmx_pack_q4_from_vk / tf_hmx_gemm_q4_bf16 (the HMX path), cuda_attention.zig lines 120-330, inverseFrequencies.
- Its qsa_attn.comp/qsa_attn_mb.comp copies in scratch were identical to the tree (md5 aed14fe5…/9719b72f…), so no changes there.
- LESSON: keep deliberation short, write code early, commit often. Don't re-read the whole engine.

## Progress 12-29 (third pass: indexer load + projection + per-site buffers)

Commit 2f9cbc66f (HEAD): vk_engine.zig
- loads the 33 indexer tensors: for every indexed-attention layer (layers that have the tensor) and mtp.layers.0:
  index_qk_proj.weight [640,2048] via loadDenseChunked (q4 when q4_mode, like q_proj), q_layernorm/k_layernorm [128]
  via loadF32Vec centered=true (= 1+gamma; qsa_idx_prep/pool multiply by it).
- per site in LayerSets/MtpSets: b_qsa_iqn_id, b_qsa_ikn_id, b_qsa_ik_id (4*128 bf16, unfinished block),
  b_qsa_pool_id ((MAX_CTX+3)/4*128 bf16), s_qsa_idx_proj (set: b_mixed -> b_qsa_iqk, shared m2_mult*640 bf16).
- decode path (recordFront): after q/k/v, if TF_VK_QSA_IDX=1 and the site has a set, dispatch the 640-row proj
  (p_gemv_m2 when mtp, p_gemv otherwise; PcQ8/PcQ8M2 n=640, k=D, out_off 0, y_stride 640). mtp draft head dispatches
  its own after k/v (VK_PIPE_Q8_GEMV).
- default off (eng.qsa_idx): dense path unchanged. Phone A/B this build: short 3e59ac5d86f4a2d2, essay 48206c7949a57d14
  (same with TF_VK_QSA_IDX=1; hits/misses unchanged).

## Still to do
- qsa_idx_prep dispatch (decode/m2/mb) writing IK/IQ from b_qsa_iqk; then pool per completed block; score/select when
  completed blocks > 512; sparse=1 on qsa_attn; m2 (recordFrontM2) and mb (recordFrontMb) projection dispatches; HMX prefill path.
- snapshots/prefix reuse of index keys/pools; MAX_CTX raise.

## Progress 12-29 (fourth pass: indexer dispatch chain wired; host-verified; phone offline)

HEAD after this note: see git log (commits ed76c159f .. ac79cdf99 + this note).
- vk_engine.zig: pipes 66..69 VK_PIPE_QSA_IDX_{PREP,POOL,SCORE,SELECT} + spv embeds (4,28)/(3,16)/(3,8)/(2,16).
- decode recordFront (after the 640-row projection, gated TF_VK_QSA_IDX and site has s_qsa_idx_prep):
  idx_prep(pos) every token -> IK ring[4x128] + IQ[4x128]; idx_pool(block0=complete-1) when pos%4==3;
  when complete = (pos+1)/4 > qsa_top (512): idx_score(block0=0, complete) + idx_select(complete, ntok, top, ratio=4)
  -> pc.sparse=1, pc.nids = top*4 + (ntok - complete*4) on qsa_attn (decode only; m2/mb stay dense).
- per-site buffers: b_qsa_iq (4x128), b_qsa_ids (2052), b_qsa_sc (blocks) per indexed layer (shared ones were wrong:
  each layer selects its own ids/queries). IK is a 4-token ring again (prep writes pos&3, pool reads 0..3).
- TF_VK_QSA_TOP (default 512): threshold override for testing. TF_VK_QSA_IDX_DBG prints VK_QSA_SEL lines
  (pos, complete, nids, sorted, first 8 ids, last 4 ids) from the first indexed site; TF_VK_QSA_DUMP=<file>
  writes complete,nids,top + SC[complete] + IDS[nids]; TF_VK_QSA_DUMP_IQ=<file> writes IQ(1024B) + POOL(complete*256B).
- select shader: tie handling fixed (blocks with k == cutk included up to `needed`, earlier blocks first).

Verified on the HOST rig (lavapipe, x86_64, same sources/shaders, out128k build):
- p550 (551 tok), gate off vs on: logits_sha 76fcc23b772f4392 both -> below threshold is bit-identical, sparse not taken.
- TF_VK_QSA_TOP=64, p550: GPU SC vs CPU reference (IQ, POOL dumped from the same buffers): max abs err 1.3e-6;
  selected blocks == CPU top-64 (ties earlier), ids ascending, tail tokens appended, nids = top*4 + tail.
- p2200 (2138 tok, top=512, MTP=0): sparse path runs through prefill + decode, logits_sha 1ef597cc824bb6cb,
  complete=534, nids=2049/2050, 512 blocks, sorted=1, tail [2136,2137] appended.

NOT verified on the phone: phone dropped off the LAN at ~03:00 (192.168.1.221 unreachable, adb offline) and did not
come back. Phone A/B (short/essay with gate on; p2200 gate on vs off, prefill ms) still to run:
  cd /tmp && EXTRA="QSA_IDX=1" bash ab128k.sh tf128k short.json essay.json
  EXTRA="QSA_IDX=1" bash ab128k2.sh tf128k p2200.json ; EXTRA="" bash ab128k2.sh tf128k p2200.json
  (phone build in /vol1/tensorfold/freya-build128k, 04:21; push to /data/local/tmp/tf128k before running).
Note: the pre-change baseline binary is at /data/local/tmp/tfbase (build from /tmp/qsa-base-build); p2200 dense
there gives 026aef0215ee9628 with MTP=1 and prefill ~22-24 tok/s at chunk 1024, ~16-17 tok/s at chunk 512/256.
Also seen: with TF_VK_PREFILL_CHUNK=1024 + MTP=1 the old build sometimes failed with VkSubmitFailed on p2200
after the phone had been running a while (thermal?); chunk 512/256 always completed.

Remaining: m2 (recordFrontM2) and mb (recordFrontMb) projections + indexer chain; HMX prefill path; snapshots/prefix
reuse of index keys/pools; MAX_CTX raise (stepped_ids 4096, vk_android_chat cap 4096, app budgets).

## Progress 12-29 (fifth pass: m2/mb sparse indexer chain + MAX_CTX raise; host-verified)

HEAD: c9f2a2142 (plus this note).
- vk_engine.zig: qsaIdxToken(ls, pos, iqk_off) — the per-token indexer chain used by both batched paths:
  idx_prep(pos) (IK ring + IQ) every token; idx_pool(block=pos/4) when pos%4==3; when complete=(pos+1)/4 > qsa_top:
  idx_score(0, complete) + idx_select(complete, ntok, top, 4) into the site's b_ids. Returns {sparse, nids}.
- recordFrontM2 (chunked prefill / MTP pairs): 640-row projection of both tokens via p_gemv_m2 into b_qsa_iqk
  (y_stride 640, m2 layout: token t at t*640) when TF_VK_QSA_IDX=1; then per token qsaIdxToken(pos, t*640) and its
  own qsa_attn dispatch (s_qsa_attn / s_qsa_attn_t1) with sparse/nids. Token t+1's select overwrites b_ids, so
  each token's attn is dispatched (barrier) before the next token's chain.
- recordFrontMb (stepMulti 4-token verify): 640-row projection via VK_PIPE_Q4_GEMV_SN4_MB (ls.s_qsa_idx_proj_mb,
  n=640, y_stride 640, n_tok tokens into b_qsa_iqk = m2_mult*640 bf16) then per token qsaIdxToken + one
  qsa_attn_mb dispatch per token (n_tok=1, tok_off=t, sparse/nids).
- shaders/qsa_attn_mb.comp: sparse loop bound fixed: ntok_max = (pc.sparse!=0) ? pc.nids : (pos0 + t0 + cnt)
  (was always pos0+t0+cnt, so a sparse list was truncated to the chunk end).
- qsa_attn_mb sets now bind the per-site ids buffer (ls.b_qsa_ids_id) when present, like qsa_attn; qsa_attn_d4 too.
- TF_VK_QSA_IDX_DBG now also prints VK_QSA_MB pos= complete= nids= sparse=1 per indexed token of a batched path,
  and after a submit+wait qsaDumpAfterWait() dumps the first site's SC[complete]+IDS[nids] (TF_VK_QSA_DUMP) and
  IQ+POOL (TF_VK_QSA_DUMP_IQ) using the last select's (pos, complete, nids).
- MAX_CTX: vk_android_chat.zig cap 4096 -> 16384; stepped_ids [4096] -> [16384]. Checked other fixed per-token
  arrays: tok_ns [2049] is a decode timing array (bounded by max_tokens, not context); emb scratch [4096] u8 is
  one row (D*2 = 4096 B); ple_lut 256; nothing else scales with MAX_CTX. Pooled keys ((MAX_CTX+3)/4*128 bf16 x 11
  sites) = 11.5 MB at 16384; KV 22 KB/token = 352 MB at 16384.
- App side (NOT in this worktree; report only): EngineSetup.java MAX_CTX=4096 budget and the app prompt cap must
  be raised to use 16384 (TF_VK_MAX_CTX accepts up to 16384 now).

Verified on the HOST rig (lavapipe, out128k, 12-29 05:xx):
- p550 gate off vs on (MTP=0, no chunk): logits_sha 76fcc23b772f4392 both (below threshold unchanged).
- p550, TF_VK_QSA_TOP=64, MTP=1 PREFILL_CHUNK=256 (m2 path, 552 tok): complete=137, nids=258, GPU SC vs CPU from
  dumped IQ/POOL max err 1.5e-6, selected ids == CPU top-64 (ties earlier) + tail; logits_sha 4e9ab47068f1224e.
- p550, MTP=1 MTP_DEPTH=2 (stepMulti -> mb path, 555 tok), TOP=64: complete=138, nids=258, max err 5.4e-7,
  ids == CPU top-64; logits_sha a52f4de26ff0db83.
- p550, MTP_DEPTH=2 gate off vs on (top=512, below threshold): 0686f801f602d398 both.
- p2200 (2138 tok), MTP=0, PREFILL_CHUNK=256 (chunked prefill through recordFrontM2), top=512: sparse through
  prefill+decode; two runs logits_sha 3abf73d1c4a4a490 both; VK_QSA_MB pos=2138 complete=534 nids=2051; dumped
  IDS tail [2133..2138] ascending.

Note: recordFrontMb is only reached by stepMulti (MTP depth>1); the prompt itself is read through
prefillChunk -> recordFrontM2 (2 tokens/unit), which is the path that matters at 128k and is now sparse too.

Remaining: m2/mb HMX prefill path (TF_VK_HMX_PREFILL, Hexagon v81) still dense for QSA; snapshots/prefix reuse of
IK/pools; phone A/B (phone offline since ~03:00); EngineSetup.java MAX_CTX raise (app repo).

## Progress 12-29 (sixth pass: HMX chunk prefill sparse + Adreno device-lost fix; phone A/B)

HEAD: 683304869 (plus this note).
- vk_engine.zig: in the use_hmx_chunk branch (TF_VK_HMX_PREFILL=1) the QSA attention is now sparse too:
  * s_qsa_idx_proj_ck per attention site: 640-row index projection via VK_PIPE_Q4_GEMV_SN4_MB, input b_hmx_mixed
    (the HMX A1 output), output b_qsa_iqk rows 0..n_tok-1 (y_stride 640, tok_off r0 for the stripe); b_qsa_iqk
    is sized max(m2_mult, ck_tok_pre) * 640 * 2 when HMX prefill is requested.
  * both HMX A3 paths (128-token striped pipe and the non-piped branch): after the projection + qsa_prep_mb,
    per token qsaIdxToken(ls, pos0 + r0 + t, (r0 + t) * 640) then that token's qsa_attn_mb (n_tok=1, tok_off
    r0 + t, sparse/nids) -- same scheme as recordFrontMb; dense dispatch kept when idx_ck is false.
- qsa_attn_mb split: the 6-binding/sparse qsa_attn_mb.comp FAULTED THE ADRENO 840 (VkSubmitFailed, device lost
  res=-4) even with sparse=0 -- never exercised on the phone before (it was added at e43c5ff91 and only lavapipe ran
  it). The dense path is now the ORIGINAL 5-binding qsa_attn_mb.comp (32-byte pc) again; the sparse variant is a
  new shader qsa_attn_mb_s.comp (6 bindings, 40-byte pc) on new pipe VK_PIPE_QSA_ATTN_MB_S=70, with its own sets
  (s_qsa_attn_mb_s, s_qsa_attn_d4_s); sparse dispatches pick the _S pipe+set, dense ones the original.
  Also: the _S shader routes pc.sparse!=0 to the scalar (non-subgroup) loop -- the subgroup-shuffle branch with IDS
  gathers also faulted (the subgroup path stays dense-only). Dense qsa_attn_mb dispatches now pass 32 pc bytes
  (QSA_ATTN_MB_DENSE_PC); passing 40 made Adreno drop the push constants and silently run dense.
- qsa_attn_mb_s.comp: sparse branch bound ntok_max = nids (kept from c9f2a2142).

Verified on the PHONE (S26 Ultra, 192.168.1.221, build /vol1/tensorfold/freya-build128k, 12-29 08:33+):
- p550, hmx=0 chunk=0 MTP=0 (decode): gate off vs on 94aed88e938df067 both (below threshold unchanged).
- p550, hmx=1 chunk=1024 PREFILL_MB=1: QSA_IDX=0 vs 1: b3ec9142a1fd7eb6 both (137 blocks < 512 -> dense).
- essay (128 tok), hmx=1: QSA_IDX=0 vs 1: aae28419c90d57b2 both (below threshold).
- p2200 (2138 tok), hmx=1 chunk=1024 PREFILL_MB=1, MTP=1: sparse runs through the HMX chunk prefill;
  VK_QSA_MB pos=2137 complete=534 nids=2050; TOP=512 logits_sha af2bb1c2213f3b15 (twice; dense af2bb1c2213f3b15
  too -- 512/534 blocks is nearly dense), TOP=64 -> 7df80a41f20cd10c (differs from dense: sparse taken),
  TOP=500 -> 5e6449783605178d, TOP=300 -> 69032766f119f95a. Dumped IDS sorted, tail 2132..2135.
  prefill_ms ~41-48s at chunk 1024 (~45-52 tok/s), prefill_expert_loads=13985.
- NOTE: /data/local/tmp/tf128k must contain libhmx_prefill_skel.so (copied from tf6,
  md5 fa49140b7a60cb7c542a8747daf0b435); without it VK_HMX: remote_handle_open failed rc=0x80000406 and
  hmx_prefill=0 (silent GPU fallback).
- Host: p550 gate off/on 76fcc23b772f4392 both; p550 MTP=1 chunk=256 TOP=64 acae5af665746ed2 (same as fe35b3376).

Remaining: snapshots/prefix reuse of IK/pools; phone sparse-vs-dense numeric check at TOP=512 (logits identical,
by design 512/534); EngineSetup.java MAX_CTX raise (app repo); app Fast-mode NPU path already sets HMX_PREFILL=1
and PREFILL_MB=1 so it picks this up.

## Progress 12-29 (seventh pass: AUDIT B1 fix + real A/B/A numbers; sparse is SLOWER at 2,138 tok)

Audit 2026-12-29 (AUDIT-FREYA-2026-12-29.md) B1 was real: envQsaIdx() tested `s[0] != 0` (a NUL byte), so
TF_VK_QSA_IDX=0 enabled the indexer like =1 — every earlier "gate off vs on" pair was on vs on.
Fixed in 1772eee12: accept only "1"/"true"; VK_ENGINE_READY now prints qsa_idx=0/1.

Host (lavapipe, p550, TOP=64, MTP=0, MAX_TOKENS=8):
  qsa_idx=0 (unset and =0): logits_sha 7b2e6b3fbe08134f
  qsa_idx=1:                logits_sha 250476db4bf90b81   (they differ now — before both were "on")

Phone (tf128k build 1772eee12, run128k.sh env: CTX 4096, hmx=1 chunk=1024, MTP=1, 128 tok):
  p550 TOP=64:  IDX unset -> b3ec9142a1fd7eb6 (qsa_idx=0, prefill 11,232 ms 49.06 t/s, 7.25 tok/s)
                IDX=1     -> c343158b966dd8aa (qsa_idx=1, prefill 11,981 ms 45.99 t/s, 7.66 tok/s)
  p2200 (2138 tok), TOP=512 default:
                IDX unset -> d83448ff45dc6b09  prefill 19,830 ms (107.82 t/s)  decode 10.90 tok/s
                IDX=1     -> ebcca44edefe8597  prefill 44,870 ms ( 47.65 t/s)  decode 11.10 tok/s
  => at 2,138 tokens the sparse path is 2.26x SLOWER (indexer chain: 640-row proj/token + prep/pool/
     score/select per token costs more than the 22 dropped blocks save). Sparse only pays much deeper.
  Thermal 0/level 90 at start (328 K).

## Progress 12-29 (eighth pass: reference check vs checkpoint, scale timing, prefix reuse)

### 1. Correctness vs the checkpoint (audit B2 / steering 2)

Added `TF_VK_QSA_DUMP_SITE=<path>` (f41/41bef5416, def30f9ca): dumps the first indexer site's
(scores, ids, IQ[4x128], IK[4x128], POOL[complete x 128]) plus an 8-row ring (slot = pos & 7) of
the 640-row projection output (IQK) and of the projection input (b_mixed, or b_hmx_mixed on the HMX
chunk path). `TF_VK_PREFIX_DBG=1` prints why prefix reuse did/did not fire (f91553b24).

Also fixed (41bef5416): `b_qsa_iqk` was sized for the chunk only when TF_VK_HMX_PREFILL was on, so
chunked prefill + QSA_IDX=1 + HMX off overflowed into the neighbouring buffers. Now sized whenever
TF_VK_PREFILL_CHUNK is set.

Reference script /tmp/qsa_phone_ref.py: Q4 group-64 dequant of
model.language_model.layers.<L>.self_attn.indexer.index_qk_proj.weight (same min/span/15 rule as
loadQ4Chunked), IQK = X @ Wdq^T rounded to bf16; then RMSNorm(x * 1/sqrt(mean(x^2)+1e-6) * (1+gamma))
with gamma = q/k_layernorm.weight; partial RoPE first 64 dims, halves layout, theta 1e7; pool = bf16
mean of 4 keys -> norm -> rope at block*4; score = sum_h max(dot(q_h,pool),0)/sqrt(128); select top-k
ties earlier, position order, plus unfinished-block tokens.

PHONE (S26 Ultra, 12-29 16:54, p2200 2,138 tok, CTX 4096, hmx=1 chunk=1024, MTP=1, QSA_TOP=64,
max_tokens=128, qsa_idx=1, therm 0->0, skin 36.1->?):
  hdr pos=2135 complete=534 nids=256 top=64 layer=3 rows=8 pos0=2048 chunk_ntok=88
  IQK (checkpoint Q4 g64) max abs err 3.906e-02  corr 0.999975   (max |iqk| 8.062)
  IQ  (idx_prep: rmsnorm+rope) max abs err 7.737e-03            (max |iq| 3.797)
  IQ  (full chain from checkpoint: iqk_ref -> norm -> rope) 4.442e-02
  IK  (raw key ring) 0.000e+00
  POOL (last block 533) 3.781e-03                               (max |pool| 6.219)
  SCORE 1.471e-06                                               (max score 11.2715)
  SELECT ids_match=True n=256 (cpu 256)
=> idx_prep and idx_pool now compared with an independent calculation from the checkpoint.
Host lavapipe gave the same chain (IQ 8.05e-3, POOL 3.43e-3, SCORE 1.6e-6, SELECT match) but its
IQK is 2x even 64-groups: lavapipe reports subgroup=8 while the phone has subgroup=64, so
xor_reduce16 over 16 lanes doubles even groups and drops odd ones. Host-only artifact, not a kernel bug.

### 2. Scale timing (audit B2 / steering 3)

All on the phone, same build (freya-build128k @ 41bef5416), run128k.sh env (CTX per run, hmx=1
chunk=1024, PREFILL_MB=1, MTP=1, cache 3072 MB, max_tokens=128), QSA_IDX unset vs 1.
logs: bench/results/scale128k-p4400.log, scale128k-8k16k.log.

  p4400 (4,254 tok), CTX 8192, therm 0 skin 31.8 -> 1 skin 40.3:
    gate OFF: VK_ENGINE_READY max_ctx=8192 qsa_idx=0; prefill 49,380 ms (86.15 t/s); decode 8.69 t/s
              logits_sha 07edadf8d24ec7de
    gate ON : qsa_idx=1; prefill 139,609 ms (30.47 t/s); decode 7.39 t/s; sha ed74f7961ebdaecc
              (therm 1 skin 40.3 -> 2 skin 42.3)
    gate OFF (repeat): prefill 72,638 ms (58.56 t/s); decode 7.52 t/s; sha 07edadf8d24ec7de (same)
  p7900 (7,835 tok), CTX 8192:
    gate OFF: prefill 115,758 ms (67.68 t/s); decode 2.30 t/s; sha 78f8f696df58d1df; therm 1->3 skin 38.6->42.7
    gate ON : prefill 348,208 ms (22.50 t/s); decode 8.16 t/s; sha 340e5b08934c37d7; therm 3->3 skin 42.7->45.3
  p15900 (15,916 tok), CTX 16384:
    gate OFF: prefill 319,723 ms (49.78 t/s); decode 4.12 t/s; sha 1442b6ef04a5ab8d; therm 3->3 skin 45.3->43.8
    gate ON : prefill 712,872 ms (22.33 t/s); decode 8.99 t/s; sha 7569b9b08e920897; therm 3->3 skin 43.8->43.8

  Sparse (TOP=512 default) is slower at every size: 2.8x at 4.2k, 3.0x at 7.8k, 2.2x at 15.9k.
  Decode numbers are unreliable while thermal status is 3 (throttling); the prefill comparison holds
  (same build, same session, A/B/A at 4.4k reproduces the same sha for gate OFF).
  16k fits (rss 1739 MB, swap 0); at 128k the 22 KB/token KV alone is ~2.9 GB beside 3 GB cache.

### 3. Prefix reuse / snapshots (interrupted question)

TF_VK_PREFIX_DBG=1 shows reuse never fires in a normal multi-turn chat: turn 2's token ids diverge
from eng.stepped_ids at index 34 (the assistant text re-tokenizes differently: old {248068,248069,10917}
vs new {248068,248069,10025,...}). So the comparison in vk_android_chat.zig line 209 fails and the
engine resets. Phone: reuse ON vs TF_VK_DISABLE_PREFIX_REUSE=1 gave the same logits_sha
(turn1 9b1e249198f961e0, turn2 c813ba4b8f217aff) and prefix_reused=0 both times. No snapshot
save/restore of IK/pools exists yet, and it is not being exercised by multi-turn chat today.

## Progress 12-29 (ninth pass: 32k dense fits; sparse 32k not measured — phone paused)

### Two blockers found and fixed on the way to 32k (both committed, build + pushed)

1. `chat_cli` took the messages JSON as argv: a 32k prompt is 152 KB and the kernel refused it
   (`Argument list too long`, E2BIG). `5e35ea34b` makes an argument starting with `@` name a file
   to read the JSON from; `run128k.sh` is unchanged, `/data/local/tmp/tf128k/run128k_at.sh` passes
   `@$p` (host copy: bench/run128k_at.sh, driver bench/run128k_case.sh).
2. `vk_android_chat.zig` clamped TF_VK_MAX_CTX to 16384 and `stepped_ids` was `[16384]u32`, so
   CTX=32768 was silently 16384 and 31,812 tokens gave PromptTooLong. `b86f9b7b1` raises the clamp
   to 131072 and sizes stepped_ids for 128k (512 KB, host RAM).

### 32k dense (p31900.json, 31,812 tok, CTX 32768, QSA_IDX unset) — FITS

  log bench/results/scale128k-32k-dense.log
  VK_ENGINE_READY max_ctx=32768 qsa_idx=0 cache_mb=3072 rss_mb=1599 swap_mb=130
  load_ms=20610  prefill 1,167,539 ms = 27.25 t/s (31,810 chunked, 121,007 expert loads)
  decode 51,871 ms = 2.45 t/s, mtp_acc 52/74, logits_sha 200fab3297885091
  wall 1,320 s; thermal 0 -> 2 (skin 32.7 -> 42.2); free 5.57 GB -> 7.72 GB
  Dense t/s by length: 86.2 (4.2k), 67.7 (7.8k), 49.8 (15.9k), 27.3 (31.8k) — the fall is the
  expert cache thrash, not a cliff.
  swap_mb=130 at open: 130 MB swapped, and it survived (no OOM) — 32k dense sits at the edge.

### 32k sparse — NOT MEASURED

  Started 23:00 UTC (QSA_IDX=1, CTX 32768): VK_ENGINE_READY qsa_idx=1 max_ctx=32768 rss 1608
  swap 119, then killed at 23:25 UTC when Stuart paused phone benchmarking (bench/run128k_case.sh
  now exits 3 with PHONE_PAUSED). No prefill_ms for sparse 32k. Thermal was 0 at start, 1 at kill.

### 64k dense — NOT RUN

  p63900.json (63,900 tok) is built and on the phone (/data/local/tmp/tf128k/p63900.json), never
  launched. Expectation: 32k dense already swapped 130 MB; 64k doubles the KV to ~1.4 GB beside the
  3 GB expert cache, so it will swap hard or OOM. Untested.

### Crossover

  Still unproven. Sparse was 2.2-3.0x slower from 4.2k to 15.9k (eighth pass) and at 32k the
  selection is only 512 of 7,950 blocks (6.4%). What the 16k/32k dense numbers say is that dense
  itself slows down (49.8 -> 27.3 t/s) as the 3 GB cache stops holding the working set, which is
  the mechanism that could eventually let sparse win — but with sparse prefill at ~22 t/s flat
  it needs dense to fall below ~22 t/s first, i.e. past 32k, probably at 48-64k. Measure sparse
  32k and 64k dense when the phone is back.

## Progress 12-30 (tenth pass: sparse 32k measured; dense 64k FAILED VkSubmitFailed; sparse 64k skipped)

Same build (freya-build128k @ fc6673040), same settings: hmx=1, chunk=1024, MTP=1, cache 3072 MB,
max_tokens=128. Sparse = QSA_IDX=1, dense = QSA_IDX unset (binary accepts only "1"/"true" as on).

### 32k sparse (p31900.json, 31,812 tok, CTX 32768, QSA_IDX=1) — FITS, slower prefill than dense

  log bench/results/scale128k-32k-sparse.log (second run, 04:57:49 UTC; first 23:00 UTC run was the pause kill)
  VK_ENGINE_READY max_ctx=32768 qsa_idx=1 cache_mb=3072 rss_mb=1559 swap_mb=168
  load_ms=9996  prefill 1,850,226 ms = 17.19 t/s (31,810 chunked, 117,806 expert loads)
  decode 20,204 ms = 6.29 t/s, mtp_acc 48/79, logits_sha 17b2f886e3c864f1
  wall 1,883 s; thermal 0 -> 3 (skin 35.9 -> 44.7); free 4,576,648 -> 7,739,420 kB
  vs dense 32k: prefill 27.25 t/s / decode 2.45 t/s, wall 1,320 s. Sparse prefill fell below the
  earlier ~22 t/s flat line (22.50 at 7.8k, 22.33 at 15.9k) — thermal status 3 for most of the run.
  Sparse decode (6.29) still beats dense decode (2.45) at 32k.

### 64k dense (p63900.json, 63,900 tok, CTX 65536, QSA_IDX unset) — FAILED, no result

  log bench/results/scale128k-64k-dense.log
  VK_ENGINE_READY max_ctx=65536 qsa_idx=0 cache_mb=3072 rss_mb=1607 swap_mb=145 (load OK)
  Then VK_CHAT_ERROR VkSubmitFailed — no VK_CHAT_PROFILE / VK_CHAT_DONE / logits_sha.
  wall 4,828 s (80.5 min); thermal 3 -> 3 (skin 44.1 -> 44.9); free 7,729,512 -> 7,638,944 kB
  (free after = process already exited; memory reclaimed).
  Mid-run probes (host): MemAvailable ~645-750 MB, SwapFree ~10.2 GB of 12,583,908 kB
  (~2.4 GB swap used), battery 80-81% charging, skin 44.4-45.0, thermal 3 throughout.
  Post-mortem: fold8-vk-chat (pid 31003) was NOT killed by lowmemorykiller — it exited itself
  (last logcat line 01:49:47 EST, skel unload); lowmemorykiller was reaping other background
  apps under memory pressure. So: not a clean OOM kill, but 64k dense did not fit/complete —
  VkSubmitFailed after 80 min of hard swapping at thermal 3. Not retried.

### 64k sparse — SKIPPED

  Gate was: only if dense 64k fits (rss sane, no OOM). Dense 64k did not complete, so sparse 64k
  was not run. Sparse allocates the same max_ctx KV and is slower in prefill, so it was expected
  to take >= dense 64k and hit the same submission failure under the same thermal/memory pressure.

### Crossover verdict

  Prefill t/s, dense vs sparse: 4.2k 86.15 vs 30.47; 7.8k 67.68 vs 22.50; 15.9k 49.78 vs 22.33;
  31.8k 27.25 vs 17.19. Sparse did NOT cross over at 32k — it fell, not dense. The dense fall
  (86 -> 27) is real but sparse fell faster once thermal 3 + swap set in. No crossover measured
  up to 32k; 64k is unmeasurable in this configuration (dense VkSubmitFailed at 80 min).
  Decode favours sparse at 32k (6.29 vs 2.45 t/s), but prefill dominates total wall time.
