#!/bin/sh
# build_skel.sh without Docker, for an x86-64 Linux host: the Hexagon SDK's own Linux tools run there directly.
# Builds libhmx_prefill_skel.so from our code and the MIT-licensed HMX kernels only (see build_skel.sh).
# HEXAGON_SDK_ROOT = the Hexagon SDK 6.7 directory (Community Edition: .../Hexagon_SDK/6.7.0.0).
set -eu
DIR=$(cd "$(dirname -- "$0")" && pwd)
s=${HEXAGON_SDK_ROOT:?Set HEXAGON_SDK_ROOT to the Hexagon SDK 6.7 directory}
OUT=${HMX_OUT_DIR:-$DIR/build}
mkdir -p "$OUT"
cc=$s/tools/HEXAGON_Tools/21.0.04/Tools/bin/hexagon-clang
cd "$OUT"
"$s/ipc/fastrpc/qaic/Ubuntu/qaic" -I"$s/incs" -I"$s/incs/stddef" "$DIR/hmx_prefill.idl"
CFLAGS="-mv81 -mhvx -mhvx-length=128B -mhmx -O3 -fPIC -I. -I$DIR -I$s/incs -I$s/incs/stddef -I$s/rtos/qurt/computev81/include/qurt"
"$cc" $CFLAGS -c "$DIR/hmx_prefill_dsp.c" -o dsp.o
"$cc" -mv81 -O2 -fPIC -I. -I"$s/incs" -I"$s/incs/stddef" -c hmx_prefill_skel.c -o skel.o
"$cc" -mv81 -shared -nostdlib -Wl,-z,max-page-size=16384 -o libhmx_prefill_skel.so dsp.o skel.o -lm
ls -l "$OUT/libhmx_prefill_skel.so"
