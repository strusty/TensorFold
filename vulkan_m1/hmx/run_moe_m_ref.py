#!/usr/bin/env python3
"""CPU reference for the M-batched (prefill) fused Qwen4 MoE layer on HMX.

Same 8 random Q2 experts as run_moe_ref.py, but M tokens x (M x 8) router
weights; each token's output is sum_e w[m,e] * MoE_e(x[m]). Runs
test_hmx_moe_m on the phone and compares against a numpy fp32 reference.

usage: run_moe_m_ref.py <test_bin> <workdir> [K] [mi] [M] [mode] [do_prof]
"""
import os, sys, subprocess, struct
import numpy as np

test_bin, work = sys.argv[1], sys.argv[2]
K = int(sys.argv[3]) if len(sys.argv) > 3 else 2048
MI = int(sys.argv[4]) if len(sys.argv) > 4 else 512
M = int(sys.argv[5]) if len(sys.argv) > 5 else 8
MODE = int(sys.argv[6]) if len(sys.argv) > 6 else 0
DO_PROF = int(sys.argv[7]) if len(sys.argv) > 7 else 0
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

def to_bf16(a):
    u = a.astype(np.float32).view(np.uint32)
    u = u + 0x7FFF + ((u >> 16) & 1)
    return (u >> 16).astype(np.uint16)

# M tokens of bf16 activation
x = (rng.standard_normal((M, K)).astype(np.float32) * 0.5)
x_bf16 = to_bf16(x)
xf = (x_bf16.astype(np.uint32) << 16).view(np.float32)   # (M,K)

# per-token router weights, M x 8: softmax of the logits (what the real router
# produces), bf16 rounded then widened, as the host does. Keeps the layer
# output inside fp16 range at every M.
logits = rng.standard_normal((M, E)).astype(np.float32)
logits -= logits.max(axis=1, keepdims=True)
wexp = np.exp(logits)
w_raw = (wexp / wexp.sum(axis=1, keepdims=True)).astype(np.float32)
w_bf16 = to_bf16(w_raw)
w_f = (w_bf16.astype(np.uint32) << 16).view(np.float32)   # (M,E)

# ---- reference: fp32 math, dense over all 8 experts with per-token weights
out_ref = np.zeros((M, D), dtype=np.float32)
for e in range(E):
    g = (xf @ mats[3*e].T) * np.float32(gs_list[3*e])
    uu = (xf @ mats[3*e+1].T) * np.float32(gs_list[3*e+1])
    act = (g / (np.float32(1.0) + np.exp(-g))) * uu
    y = (act @ mats[3*e+2].T) * np.float32(gs_list[3*e+2])
    out_ref += w_f[:, e:e+1] * y

open(os.path.join(work, 'moe_w_q2.bin'), 'wb').write(w_all)
open(os.path.join(work, 'moe_s_fp8.bin'), 'wb').write(s_all)
open(os.path.join(work, 'moe_xM_bf16.bin'), 'wb').write(x_bf16.tobytes())
open(os.path.join(work, 'moe_gs.f32'), 'wb').write(np.array(gs_list, dtype=np.float32).tobytes())
open(os.path.join(work, 'moe_wM.f32'), 'wb').write(w_f.tobytes())

ADB = os.environ.get('ADB', '/vol1/tensorfold/android-sdk/platform-tools/adb')
SER = '192.168.1.221:5555'
def adb(*a, **kw):
    return subprocess.run([ADB, '-s', SER, *a], check=True, **kw)

for f in ('moe_w_q2.bin', 'moe_s_fp8.bin', 'moe_xM_bf16.bin', 'moe_gs.f32',
          'moe_wM.f32', 'libtensorfold_vulkan.so', os.path.basename(test_bin)):
    adb('push', os.path.join(work, f), '/data/local/tmp/tf4/' + f)
adb('push', os.path.join(work, 'hmx/libhmx_prefill_skel.so'), '/data/local/tmp/tf4/libhmx_prefill_skel.so')

tbn = os.path.basename(test_bin)
cmd = (f"cd /data/local/tmp/tf4 && LD_LIBRARY_PATH=/data/local/tmp/tf4 "
       f"ADSP_LIBRARY_PATH=\"/data/local/tmp/tf4;/vendor/lib/rfsa/dsp/sdk;/vendor/lib/rfsa/adsp\" "
       f"./{tbn} moe_w_q2.bin moe_s_fp8.bin moe_xM_bf16.bin moe_gs.f32 moe_wM.f32 {K} {MI} {M} moe_outM.bin {MODE} {DO_PROF}")
print('$', cmd)
r = subprocess.run([ADB, '-s', SER, 'shell', cmd], capture_output=True, text=True)
print(r.stdout, r.stderr)
if r.returncode != 0:
    sys.exit(r.returncode)

adb('pull', '/data/local/tmp/tf4/moe_outM.bin', os.path.join(work, 'moe_outM.bin'))
raw = open(os.path.join(work, 'moe_outM.bin'), 'rb').read()
assert len(raw) == M * K * 2, (len(raw), M * K * 2)
OUT = (np.frombuffer(raw, dtype=np.uint16).reshape(M, K).astype(np.uint32) << 16).view(np.float32)

diff = np.abs(OUT - out_ref)
maxabs = float(diff.max())
denom = float(np.abs(out_ref).max())
rel = maxabs / denom
rel_rms = float(np.sqrt(((OUT - out_ref) ** 2).mean()) / np.sqrt((out_ref ** 2).mean()))
print(f"MoE layer M={M} K={K} mi={MI} 8 experts  gs={np.round(gs_list[:3],4)}...")
print(f"ref max|.|={denom:.6f}  out max|.|={np.abs(OUT).max():.6f}")
print(f"max abs error = {maxabs:.6f}")
print(f"relative (to max|ref|) = {rel:.6e}")
print(f"relative RMS = {rel_rms:.6e}")
print(f"row0 ref[:6] = {np.round(out_ref[0, :6], 5)}")
print(f"row0 out[:6] = {np.round(OUT[0, :6], 5)}")
print("PASS" if rel < 1e-2 else "FAIL")
