#!/usr/bin/env python3
"""Real-weight check: takes one 987136-byte expert record from the phone's
experts_q2.bin, slices the gate matrix (N=512, K=2048), runs it through the
HMX Q2 path, compares against CPU dequant+matmul.

Record layout (vk_engine ExpertCache.plan, exp_bits=2, mi=512, d=2048):
  gate_w 262144 | up_w 262144 | down_w 262144 | gate_s 65536 | up_s 65536
  | down_s 65536 | gs_gate f32 | gs_up f32 | gs_down f32  = 987136 bytes.
"""
import os, sys, subprocess, struct
import numpy as np

work = sys.argv[1]
M = int(sys.argv[2]) if len(sys.argv) > 2 else 4
K, N = 2048, 512

raw = open(os.path.join(work, 'rec0.bin'), 'rb').read()
assert len(raw) == 987136, len(raw)
gate_w = raw[:262144]

# decode 2-bit -> float via the shader codebook
codes = np.zeros((N, K), dtype=np.uint8)
w32 = np.frombuffer(gate_w, dtype=np.uint32).reshape(N, K // 16)
for i in range(16):
    codes[:, i::16] = (w32 >> np.uint32(2 * i)) & 3
mag_lo = np.float32(struct.unpack('<f', struct.pack('<I', 0x3f89e1b1))[0])
mag_hi = np.float32(struct.unpack('<f', struct.pack('<I', 0x407bc9ef))[0])
W = np.where((codes & 1) != 0, mag_hi, mag_lo) * np.where((codes & 2) != 0, np.float32(-1), np.float32(1))

rng = np.random.default_rng(7)
A = rng.standard_normal((M, K)).astype(np.float32) * 0.5
u = A.view(np.uint32)
u = u + 0x7FFF + ((u >> 16) & 1)
A_bf16 = (u >> 16).astype(np.uint16)
A_f = (A_bf16.astype(np.uint32) << 16).view(np.float32)
ref = A_f @ W.T

open(os.path.join(work, 'w_q2.bin'), 'wb').write(gate_w)
open(os.path.join(work, 'a_bf16.bin'), 'wb').write(A_bf16.tobytes())

ADB = os.environ.get('ADB', '/vol1/tensorfold/android-sdk/platform-tools/adb')
SER = '192.168.1.221:5555'
def adb(*a, **kw):
    return subprocess.run([ADB, '-s', SER, *a], check=True, **kw)

for f in ('w_q2.bin', 'a_bf16.bin', 'test_hmx_q2'):
    adb('push', os.path.join(work, f), '/data/local/tmp/tf4/' + f)
cmd = (f"cd /data/local/tmp/tf4 && LD_LIBRARY_PATH=/data/local/tmp/tf4 "
       f"ADSP_LIBRARY_PATH=\"/data/local/tmp/tf4;/vendor/lib/rfsa/dsp/sdk;/vendor/lib/rfsa/adsp\" "
       f"./test_hmx_q2 w_q2.bin a_bf16.bin {M} {K} {N} c_out.bin")
r = subprocess.run([ADB, '-s', SER, 'shell', cmd], capture_output=True, text=True)
print(r.stdout, r.stderr)
if r.returncode != 0: sys.exit(r.returncode)
adb('pull', '/data/local/tmp/tf4/c_out.bin', os.path.join(work, 'c_out.bin'))
C = (np.frombuffer(open(os.path.join(work, 'c_out.bin'), 'rb').read(), dtype=np.uint16)
     .reshape(M, N).astype(np.uint32) << 16).view(np.float32)

diff = np.abs(C - ref)
maxabs = float(diff.max()); denom = float(np.abs(ref).max())
print(f"REAL expert record gate matrix  M={M} K={K} N={N}")
print(f"ref max|.|={denom:.6f}   out max|.|={np.abs(C).max():.6f}")
print(f"max abs error   = {maxabs:.6f}")
print(f"relative (max)  = {maxabs/denom:.6e}")
print(f"relative RMS    = {float(np.sqrt(((C-ref)**2).mean())/np.sqrt((ref**2).mean())):.6e}")
print("sample ref[0,:6] =", np.round(ref[0,:6], 4))
print("sample out[0,:6] =", np.round(C[0,:6], 4))
print("PASS" if maxabs/denom < 1e-2 else "FAIL")
