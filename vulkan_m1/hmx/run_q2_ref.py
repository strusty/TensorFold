#!/usr/bin/env python3
"""CPU reference for the Q2->HMX test: generates random 2-bit weights + bf16
activations, runs the on-phone HMX test, compares against a CPU dequant+matmul.

usage: run_q2_ref.py <test_bin> <workdir> [M]
"""
import os, sys, subprocess, struct
import numpy as np

test_bin, work = sys.argv[1], sys.argv[2]
M = int(sys.argv[3]) if len(sys.argv) > 3 else 4
K, N = 2048, 512
rng = np.random.default_rng(1234)

# ---- 2-bit weights, vk_engine layout: [N, K/16] uint32, weight i at bits 2*(i%16)
codes = rng.integers(0, 4, size=(N, K), dtype=np.uint8)
w32 = np.zeros((N, K // 16), dtype=np.uint32)
for i in range(16):
    w32 |= codes[:, i::16].astype(np.uint32) << np.uint32(2 * i)
w_bytes = w32.tobytes()
assert len(w_bytes) == N * (K // 16) * 4

# ---- codebook exactly as the shader: mag from float bits, sign from bit1
mag = np.where((codes & 1) != 0, np.float32(struct.unpack('<f', struct.pack('<I', 0x407bc9ef))[0]),
               np.float32(struct.unpack('<f', struct.pack('<I', 0x3f89e1b1))[0]))
sign = np.where((codes & 2) != 0, np.float32(-1.0), np.float32(1.0))
W = (mag * sign).astype(np.float32)

# ---- bf16 activations
A = (rng.standard_normal((M, K)).astype(np.float32) * 0.5)
u = A.view(np.uint32)
lsb = (u >> 16) & 1
u = u + 0x7FFF + lsb
A_bf16 = (u >> 16).astype(np.uint16)

def bf16_to_f32(x):
    return (x.astype(np.uint32) << 16).view(np.float32)

A_f = bf16_to_f32(A_bf16)

# ---- fp8 E4M3 per-16-block scales [N, K/16] + global gs (shader fp8_e4m3 rule)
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

s_raw = rng.integers(0, 256, size=(N, K // 16), dtype=np.uint8)
s_raw[(s_raw == 0x7f) | (s_raw == 0xff)] = 0x38  # avoid NaN
S = fp8_e4m3_decode(s_raw)
gs = float(np.float32(rng.uniform(0.5, 2.0)))
S_exp = np.repeat(S, 16, axis=1)
ref = (A_f @ (W * S_exp).T) * np.float32(gs)

open(os.path.join(work, 'w_q2.bin'), 'wb').write(w_bytes)
open(os.path.join(work, 's_fp8.bin'), 'wb').write(s_raw.tobytes())
open(os.path.join(work, 'a_bf16.bin'), 'wb').write(A_bf16.tobytes())

# push and run
ADB = os.environ.get('ADB', '/vol1/tensorfold/android-sdk/platform-tools/adb')
SER = '192.168.1.221:5555'
def adb(*a, **kw):
    return subprocess.run([ADB, '-s', SER, *a], check=True, **kw)

for f in ('w_q2.bin', 's_fp8.bin', 'a_bf16.bin', 'test_hmx_q2'):
    adb('push', os.path.join(work, f), '/data/local/tmp/tf4/' + f)
cmd = (f"cd /data/local/tmp/tf4 && LD_LIBRARY_PATH=/data/local/tmp/tf4 "
       f"ADSP_LIBRARY_PATH=\"/data/local/tmp/tf4;/vendor/lib/rfsa/dsp/sdk;/vendor/lib/rfsa/adsp\" "
       f"./test_hmx_q2 w_q2.bin a_bf16.bin {M} {K} {N} c_out.bin s_fp8.bin {gs!r}")
print('$', cmd)
r = subprocess.run([ADB, '-s', SER, 'shell', cmd], capture_output=True, text=True)
print(r.stdout, r.stderr)
if r.returncode != 0:
    sys.exit(r.returncode)

adb('pull', '/data/local/tmp/tf4/c_out.bin', os.path.join(work, 'c_out.bin'))
raw = open(os.path.join(work, 'c_out.bin'), 'rb').read()
assert len(raw) == M * N * 2, len(raw)
C = bf16_to_f32(np.frombuffer(raw, dtype=np.uint16).reshape(M, N))

diff = np.abs(C - ref)
maxabs = float(diff.max())
denom = float(np.abs(ref).max())
print(f"M={M} K={K} N={N} gs={gs:.6f} (with fp8 S + gs)")
print(f"ref  max|.|={denom:.6f}  mean|.|={np.abs(ref).mean():.6f}")
print(f"out  max|.|={np.abs(C).max():.6f}")
print(f"max abs error   = {maxabs:.6f}")
print(f"relative (to max|ref|) = {maxabs/denom:.6e}")
print(f"relative RMS    = {float(np.sqrt(((C-ref)**2).mean())/np.sqrt((ref**2).mean())):.6e}")
print("sample ref[0,:6] =", np.round(ref[0,:6], 5))
print("sample out[0,:6] =", np.round(C[0,:6], 5))
ok = maxabs / denom < 1e-2
print("PASS" if ok else "FAIL")
