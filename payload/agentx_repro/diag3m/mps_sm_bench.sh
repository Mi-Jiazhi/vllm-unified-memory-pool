#!/usr/bin/env bash
# Under MPS (as Unified KV runs P): does a resident 4-CTA kernel in another MPS
# client slow P's persistent GEMMs, and does CUDA_MPS_ACTIVE_THREAD_PERCENTAGE on
# the GEMM client (fewer SMs reported -> smaller grids) avoid it? GPU 0 only.
set -u
TREE=/dockerdata/agentx_repro/trees/headrb1_fix
PY=/dockerdata/vllm-unified-memory-pool/.venv/bin/python
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/usr/local/cuda VLLM_USE_DEEP_GEMM=1 PYTHONPATH=$TREE:${TREE}_ext
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mpsbench/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/mpsbench/log
mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
nvidia-cuda-mps-control -d
sleep 2
cleanup() { echo quit | nvidia-cuda-mps-control; sleep 2; }
trap cleanup EXIT

bench() {  # bench LABEL [PERCENT]
  env ${2:+CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=$2} $PY - "$1" <<'EOF' 2>&1 | grep -vE "qutlass|INFO"
import sys, torch
from vllm.third_party.deep_gemm.utils.math import per_block_cast_to_fp8, per_token_cast_to_fp8
from vllm.utils import deep_gemm as vdg
sms = torch.cuda.get_device_properties(0).multi_processor_count
m, n, k = 8192, 7168, 4096
x = torch.randn(m, k, device='cuda', dtype=torch.bfloat16); w = torch.randn(n, k, device='cuda', dtype=torch.bfloat16)
a = per_token_cast_to_fp8(x, use_ue8m0=True); b = per_block_cast_to_fp8(w, use_ue8m0=True)
d = torch.empty(m, n, device='cuda', dtype=torch.bfloat16); wt = w.t().contiguous(); c = torch.empty_like(d)
def t(fn, iters=20):
    for _ in range(5): fn()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters): fn()
    e1.record(); e1.synchronize(); return e0.elapsed_time(e1) / iters
dg = t(lambda: vdg.fp8_gemm_nt(a, b, d)); cb = t(lambda: torch.matmul(x, wt, out=c))
print(f"{sys.argv[1]:48s} SMs seen={sms:3d} deepgemm_num_sms={vdg.get_num_sms() if hasattr(vdg,'get_num_sms') else '?'}  DeepGEMM {dg:6.3f} ms  cuBLAS {cb:6.3f} ms", flush=True)
EOF
}

bench "no resident kernel, no limit"
bench "no resident kernel, limit 95%" 95
# Resident 4-CTA kernel in a separate MPS client for ~60 s.
$PY - <<'EOF' &
import time, torch, triton, triton.language as tl
@triton.jit
def spin(flag, out, n):
    c = 0
    while (tl.load(flag, volatile=True) == 0) & (c < n):
        c += 1
    tl.store(out + tl.program_id(0), c)
flag = torch.zeros(1, device='cuda', dtype=torch.int32); out = torch.zeros(4, device='cuda', dtype=torch.int32)
spin[(4,)](flag, out, 300_000_000, num_warps=32)
torch.cuda.synchronize(); print('resident kernel finished, polls', out.tolist(), flush=True)
EOF
RES=$!
sleep 8
bench "resident 4-CTA kernel, no limit"
bench "resident 4-CTA kernel, limit 95%" 95
bench "resident 4-CTA kernel, limit 90%" 90
wait $RES
