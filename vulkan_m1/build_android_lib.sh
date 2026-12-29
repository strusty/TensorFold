#!/bin/sh
# Builds libtensorfold_vulkan.so (arm64, Android API 28) and fold8-vk-chat, a command-line chat over the same C ABI.
set -eu
. "$(dirname -- "$0")/toolchain.sh"
CLANG28="$TOOL/bin/aarch64-linux-android28-clang"
LIB28="$SYSROOT/usr/lib/aarch64-linux-android/28"

compile_shaders
write_libc 28 "$VK_OUT_DIR/libc28.txt"

"$CLANG28" -O3 -fPIC -c "$ROOT/vulkan_m1/vk_layer0.c" -o "$VK_OUT_DIR/vk_layer0_pic.o"
"$CLANG28" -O3 -fPIC -march=armv8.2-a+fp16 -c "$ROOT/vulkan_m1/vk_hmx_bridge.c" -o "$VK_OUT_DIR/vk_hmx_bridge_pic.o"

"$ZIG" build-lib -dynamic --name tensorfold_vulkan -O ReleaseFast \
  -target aarch64-linux-android \
  -mcpu baseline \
  --libc "$VK_OUT_DIR/libc28.txt" \
  -I "$ROOT/vulkan_m1" \
  -I "$SYSROOT/usr/include" \
  -L "$LIB28" \
  -lc -lvulkan -lm \
  "$VK_OUT_DIR/vk_layer0_pic.o" \
  "$VK_OUT_DIR/vk_hmx_bridge_pic.o" \
  --dep qwen4 --dep hybrid_ngram --dep tokenizer --dep template \
  -Mroot="$ROOT/vulkan_m1/vk_android_chat.zig" \
  --dep core --dep hybrid_ngram --dep sys \
  -Mqwen4="$ROOT/zig/qwen4_family.zig" \
  -Mhybrid_ngram="$ROOT/zig/src/families/flashnext/ngram_geometry.zig" \
  --dep checkpoint_eos \
  -Mtokenizer="$ROOT/zig/src/core/tokenizer/tokenizer.zig" \
  -Mcheckpoint_eos="$ROOT/zig/src/core/tokenizer/eos.zig" \
  --dep sys \
  -Mtemplate="$ROOT/zig/src/core/template/template.zig" \
  --dep bf16_round --dep sys --dep profile --dep save_guard --dep checkpoint_config \
  -Mcore="$ROOT/zig/src/core/root.zig" \
  -Mbf16_round="$ROOT/zig/src/core/bf16_round.zig" \
  -Msys="$ROOT/zig/src/platform/sys.zig" \
  -Mprofile="$ROOT/zig/src/core/profile.zig" \
  -Msave_guard="$ROOT/zig/src/core/save_guard.zig" \
  -Mcheckpoint_config="$ROOT/zig/src/core/checkpoint_config.zig" \
  -z max-page-size=16384 -z common-page-size=16384 \
  -femit-bin="$VK_OUT_DIR/libtensorfold_vulkan.so"

# A small command-line chat that calls the library the way an app's JNI bridge does: one process, one turn per argument.
# An argument starting with @ names a file holding the messages JSON: a 32k-token prompt is ~150 KB and
# the kernel refuses an argv that long (E2BIG), so long prompts have to come from a file.
cat > "$VK_OUT_DIR/chat_cli.c" <<'CLI'
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
extern int tf_chat_generate_messages(const char*, const uint8_t*, size_t, void(*)(void*, const uint8_t*, size_t), void*);
static size_t prev_len = 0;
static void on_tok(void *opaque, const uint8_t *bytes, size_t n) {
    (void)opaque;
    if (n > prev_len) {
        fwrite(bytes + prev_len, 1, n - prev_len, stdout);
        fflush(stdout);
    }
    prev_len = n;
}
static char *slurp(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return NULL; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *b = malloc((size_t)n + 1);
    if (!b || fread(b, 1, (size_t)n, f) != (size_t)n) { fclose(f); free(b); return NULL; }
    b[n] = 0; fclose(f); return b;
}
int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: fold8-vk-chat <model_dir> <messages_json|@file> [messages_json_turn2|@file]\n"); return 2; }
    for (int i = 2; i < argc; ++i) {
        prev_len = 0;
        fprintf(stderr, "\n=== TURN %d ===\n", i - 1);
        char *buf = NULL; const char *msg = argv[i];
        if (argv[i][0] == '@') { buf = slurp(argv[i] + 1); if (!buf) return 2; msg = buf; }
        int rc = tf_chat_generate_messages(argv[1], (const uint8_t*)msg, strlen(msg), on_tok, NULL);
        free(buf);
        fprintf(stdout, "\n");
        if (rc != 0) return rc;
    }
    return 0;
}
CLI

"$CLANG28" -O2 "$VK_OUT_DIR/chat_cli.c" \
  -L "$VK_OUT_DIR" -ltensorfold_vulkan -Wl,-rpath,'$ORIGIN' \
  -o "$VK_OUT_DIR/fold8-vk-chat"

ls -lh "$VK_OUT_DIR/libtensorfold_vulkan.so" "$VK_OUT_DIR/fold8-vk-chat"
