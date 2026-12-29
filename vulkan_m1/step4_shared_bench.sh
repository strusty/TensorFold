#!/bin/sh
# Step 4: shared expert on HMX vs GPU at M=1 (single-token decode, MTP off).
# usage: step4_shared_bench.sh <label-prefix> [prompt.json] [MAXTOK]
# Runs two turns on the same prompt: baseline (GPU shared expert) and TF_VK_HMX_SHARED=1,
# then prints ms/token and logits_sha for both.
set -eu
. /vol1/tensorfold/bench/dev.sh
export DEV=/data/local/tmp/tfdec
: "${MODEL_DIR:=/sdcard/Android/data/tech.dreamgirl.localai/files/model}"
export MODEL_DIR
label=${1:-s4-shared}
prompt=${2:-essay.json}
: "${MAXTOK:=64}"
common="TF_VK_MAX_CTX=8192 TF_VK_EXP_Q2=1 TF_VK_HMX_PREFILL=1 TF_VK_PREFILL_CHUNK=1024 TF_VK_PREFILL_MOE_MB=1 TF_VK_PREFILL_MB=1 TF_VK_Q2_PACK=1 TF_VK_CACHE_MB=3072 TF_VK_MTP=0 TF_VK_DECODE_PROFILE=1"
export MAXTOK
flock -w 1800 /vol1/tensorfold/phone-run.lock sh -c "
  adb_s push /vol1/tensorfold/freya-build-decode/libtensorfold_vulkan.so /vol1/tensorfold/freya-build-decode/fold8-vk-chat \$DEV/ >/dev/null
  adb_s push /vol1/tensorfold/freya-build-decode/hmx/libhmx_prefill_skel.so \$DEV/ >/dev/null
  adb_s shell chmod 755 \$DEV/fold8-vk-chat
"
flock -w 1800 /vol1/tensorfold/phone-run.lock /vol1/tensorfold/bench/run.sh "$label-gpu" "$common" "$prompt"
flock -w 1800 /vol1/tensorfold/phone-run.lock /vol1/tensorfold/bench/run.sh "$label-hmx" "$common TF_VK_HMX_SHARED=1" "$prompt"
for t in gpu hmx; do
  echo "== $label-$t"
  grep -E "VK_CHAT_DONE|VK_HMX_SHARED_(PACK|STAT|FAIL)" /vol1/tensorfold/bench/results/"$label-$t".log | tail -4
done
