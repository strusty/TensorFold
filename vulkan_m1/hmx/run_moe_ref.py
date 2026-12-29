#!/usr/bin/env python3
"""CPU reference for the fused Qwen4 MoE layer on Hexagon HMX.

Generates 8 random Q2 experts (gate [512x2048], up [512x2048], down [2048x512])
with fp8 E4M3 per-16-block scales + per-projection gs, a bf16 activation
x (1x2048) and 8 router weights. Runs test_hmx_moe on the phone, compares
against a numpy reference.

usage: run_moe_ref.py <test_bin> <workdir> [K] [mi]
"""
import os, sys, subprocess, struct
import numpy as np

test_bin, work = sys.argv[1], sys.argv[2]
K = int(sys.argv[3]) if len(sys.argv) > 3 else 2048
MI = int(sys.argv[4]) if len(sys.argv) > 4 else 512
MODE = int(sys.argv[5]) if len(sys.argv) > 5 else 0
DO_PROF = int(sys.argv[6]) if len(sys.argv) > 6 else 0
D = K
E = 8
rng = np.random.default_rng(4242)

mag_lo = np.float32(struct.unpack('<f', struct.pack('<I', 0x3f89e1b1))[0])
mag_hi = np.float32(struct.unpack('<f', struct.pack('<I', 0x407bc9ef))[0])

def fp8_e4m3_decode(c):
    c = c.astype(np.uint32)
    e = (c >> 3) & 15
    m = c & 7
    sign = (c & 128) << 24
    out = np.zeros(c.shape, dtype=np.uint32)
    sub = (e == 0)
    out[sub] = (sign[sub] | (np.float32(1.0 / 512.0) * m[sub]).astype(np.float32).view(np.uint32))
    out[~sub] = (sign[~sub] | ((e[~sub] + 120) << 23) | (m[~sub] << 20))
    return out.view(np.float32)

def make_matrix(n, k, rng):
    codes = rng.integers(0, 4, size=(n, k), dtype=np.uint8)
    w32 = np.zeros((n, k // 16), dtype=np.uint32)
    for i in range(16):
        w32 |= codes[:, i::16].astype(np.uint32) << np.uint32(2 * i)
    W = (np.where((codes & 1) != 0, mag_hi, mag_lo)
         * np.where((codes & 2) != 0, np.float32(-1), np.float32(1)))
    # realistic fp8 E4M3 scales: 0..0x30 -> 0 .. 0.5, keeps fp16 HMX accumulators in range
    s_raw = rng.integers(0, 0x31, size=(n, k // 16), dtype=np.uint8)
    S = fp8_e4m3_decode(s_raw)
    gs = float(np.float32(rng.uniform(0.5, 2.0)))
    W_eff = W * np.repeat(S, 16, axis=1)
    return w32.tobytes(), s_raw.tobytes(), W_eff, gs

w_parts, s_parts, mats, gs_list = [], [], [], []
for e in range(E):
    for (n, k) in ((MI, D), (MI, D), (D, MI)):
        wb, sb, Weff, gs = make_matrix(n, k, rng)
        w_parts.append(wb); s_parts.append(sb); mats.append(Weff); gs_list.append(gs)

w_all = b''.join(w_parts)
s_all = b''.join(s_parts)
assert len(w_all) == E * (2 * MI * (D // 16) * 4 + D * (MI // 16) * 4)
assert len(s_all) == E * (2 * MI * (D // 16) + D * (MI // 16))

# bf16 activation x (1 x K)
x = (rng.standard_normal((1, K)).astype(np.float32) * 0.5)
u = x.view(np.uint32)
u = u + 0x7FFF + ((u >> 16) & 1)
x_bf16 = (u >> 16).astype(np.uint16)
xf = (x_bf16.astype(np.uint32) << 16).view(np.float32)   # (1,K)

# router weights (as bf16, widened to float on the host)
w_raw = rng.standard_normal(E).astype(np.float32)
wu = w_raw.view(np.uint32)
wu = wu + 0x7FFF + ((wu >> 16) & 1)
w_bf16 = (wu >> 16).astype(np.uint16)
w_f = (w_bf16.astype(np.uint32) << 16).view(np.float32)

# ---- reference: fp32 math
out_ref = np.zeros((1, D), dtype=np.float32)
for e in range(E):
    g = (xf @ mats[3*e].T) * np.float32(gs_list[3*e])
    uu = (xf @ mats[3*e+1].T) * np.float32(gs_list[3*e+1])
    act = (g / (np.float32(1.0) + np.exp(-g))) * uu
    y = (act @ mats[3*e+2].T) * np.float32(gs_list[3*e+2])
    out_ref += np.float32(w_f[e]) * y

open(os.path.join(work, 'moe_w_q2.bin'), 'wb').write(w_all)
open(os.path.join(work, 'moe_s_fp8.bin'), 'wb').write(s_all)
open(os.path.join(work, 'moe_x_bf16.bin'), 'wb').write(x_bf16.tobytes())
open(os.path.join(work, 'moe_gs.f32'), 'wb').write(np.array(gs_list, dtype=np.float32).tobytes())
open(os.path.join(work, 'moe_w.f32'), 'wb').write(np.array(w_f, dtype=np.float32).tobytes())

ADB = os.environ.get('ADB', '/vol1/tensorfold/android-sdk/platform-tools/adb')
SER = '192.168.1.221:5555'
def adb(*a, **kw):
    return subprocess.run([ADB, '-s', SER, *a], check=True, **kw)

for f in ('moe_w_q2.bin', 'moe_s_fp8.bin', 'moe_x_bf16.bin', 'moe_gs.f32',
          'moe_w.f32', 'libtensorfold_vulkan.so', os.path.basename(test_bin)):
    adb('push', os.path.join(work, f), '/data/local/tmp/tf4/' + f)
adb('push', os.path.join(work, 'hmx/libhmx_prefill_skel.so'), '/data/local/tmp/tf4/libhmx_prefill_skel.so')

tbn = os.path.basename(test_bin)
cmd = (f"cd /data/local/tmp/tf4 && LD_LIBRARY_PATH=/data/local/tmp/tf4 "
       f"ADSP_LIBRARY_PATH=\"/data/local/tmp/tf4;/vendor/lib/rfsa/dsp/sdk;/vendor/lib/rfsa/adsp\" "
       f"./{tbn} moe_w_q2.bin moe_s_fp8.bin moe_x_bf16.bin moe_gs.f32 moe_w.f32 {K} {MI} moe_out.bin {MODE} {DO_PROF}")
print('$', cmd)
r = subprocess.run([ADB, '-s', SER, 'shell', cmd], capture_output=True, text=True)
print(r.stdout, r.stderr)
if r.returncode != 0:
    sys.exit(r.returncode)

adb('pull', '/data/local/tmp/tf4/moe_out.bin', os.path.join(work, 'moe_out.bin'))
raw = open(os.path.join(work, 'moe_out.bin'), 'rb').read()
assert len(raw) == K * 2, len(raw)
OUT = (np.frombuffer(raw, dtype=np.uint16).reshape(1, K).astype(np.uint32) << 16).view(np.float32)

diff = np.abs(OUT - out_ref)
maxabs = float(diff.max())
denom = float(np.abs(out_ref).max())
rel = maxabs / denom
rel_rms = float(np.sqrt(((OUT - out_ref) ** 2).mean()) / np.sqrt((out_ref ** 2).mean()))
print(f"MoE layer K={K} mi={MI} 8 experts  gs={np.round(gs_list[:3],4)}...")
print(f"ref max|.|={denom:.6f}  out max|.|={np.abs(OUT).max():.6f}")
print(f"max abs error = {maxabs:.6f}")
print(f"relative (to max|ref|) = {rel:.6e}")
print(f"relative RMS = {rel_rms:.6e}")
print("sample ref[0,:6] =", np.round(out_ref[0, :6], 5))
print("sample out[0,:6] =", np.round(OUT[0, :6], 5))
print("PASS" if rel < 1e-2 else "FAIL")