"""Diagnostics only: persistent GEMMs next to a resident spinner, with and
without shrinking their grids.

Spinner: SPIN_CTAS CTAs x 256 threads x SPIN_SMEM_KB KB smem on a
non-blocking stream, same shape as diag_census/spinner.py. Kernels: DeepGEMM
fp8 1d2d (M=8192, N=7168, K=4096), cuBLAS bf16 (8192x7168x4096), Marlin MoE
mxfp4 (M=8192, 96 experts, top-6, hidden 7168, intermediate 768 per rank).
Marlin's grid follows SMCUT_MARLIN_RESERVE via smcut_shim.so (LD_PRELOAD),
which reads the variable on every call.
"""
import argparse
import ctypes
import json
import os
import sys

import torch
from torch.utils.cpp_extension import load_inline

sys.path.insert(0, '/dockerdata/vllm-unified-memory-pool')

SPIN_SRC = r"""
#include <cuda_runtime.h>
#include <torch/extension.h>

// Polls device memory only: polling a host-mapped flag adds a separate,
// much larger slowdown that the real peer-fetch kernel does not have.
__global__ void spin_kernel(const volatile int* stop) {
  extern __shared__ int smem[];
  unsigned int i = 0;
  while (true) {
    for (int k = 0; k < 4096; ++k) smem[threadIdx.x] = (int)(i++);
    if (stop[0] != 0) return;
  }
}

static int* g_stop = nullptr;
static cudaStream_t g_stream, g_ctl;

int64_t spin_start(int64_t ctas, int64_t threads, int64_t smem_bytes) {
  if (g_stop == nullptr) {
    cudaMalloc(&g_stop, sizeof(int));
    cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking);
    cudaStreamCreateWithFlags(&g_ctl, cudaStreamNonBlocking);
  }
  cudaMemsetAsync(g_stop, 0, sizeof(int), g_ctl);
  cudaStreamSynchronize(g_ctl);
  cudaFuncSetAttribute(spin_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
  spin_kernel<<<(int)ctas, (int)threads, (size_t)smem_bytes, g_stream>>>(g_stop);
  return (int64_t)cudaGetLastError();
}

void spin_stop() {
  static int one = 1;
  cudaMemcpyAsync(g_stop, &one, sizeof(int), cudaMemcpyHostToDevice, g_ctl);
  cudaStreamSynchronize(g_ctl);
  cudaStreamSynchronize(g_stream);
}
"""
SPIN_CPP = ('int64_t spin_start(int64_t ctas, int64_t threads, int64_t smem_bytes);\n'
            'void spin_stop();')


def time_ms(fn, iters):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(3):
        fn()
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iters


def build_cases():
    from vllm.utils import deep_gemm as dgu
    from vllm.third_party.deep_gemm.utils.math import (per_block_cast_to_fp8,
                                                       per_token_cast_to_fp8)
    m, n, k = 8192, 7168, 4096
    x = torch.randn(m, k, device='cuda', dtype=torch.bfloat16)
    w = torch.randn(n, k, device='cuda', dtype=torch.bfloat16)
    a_fp8 = per_token_cast_to_fp8(x, use_ue8m0=False)
    b_fp8 = per_block_cast_to_fp8(w, use_ue8m0=False)
    out = torch.empty(m, n, device='cuda', dtype=torch.bfloat16)

    def deep_gemm():
        dgu.fp8_gemm_nt(a_fp8, b_fp8, out)

    wt = w.t()

    def cublas():
        torch.mm(x, wt, out=out)

    from tests.kernels.moe.test_moe import MarlinMoEWeightData
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe
    from vllm.scalar_type import scalar_types
    experts, topk, hidden, inter = 96, 6, 7168, 768
    a = torch.randn(m, hidden, device='cuda', dtype=torch.bfloat16) / 10
    w1 = MarlinMoEWeightData.make(
        torch.randn(experts, 2 * inter, hidden, device='cuda', dtype=torch.bfloat16) / 10,
        scalar_types.float4_e2m1f, 32)
    w2 = MarlinMoEWeightData.make(
        torch.randn(experts, hidden, inter, device='cuda', dtype=torch.bfloat16) / 10,
        scalar_types.float4_e2m1f, 32)
    scores = torch.randn(m, experts, device='cuda', dtype=torch.float32)
    topk_weights, topk_ids = torch.topk(torch.softmax(scores, -1), topk)
    topk_ids = topk_ids.to(torch.int32)
    vllm_config = VllmConfig()

    def marlin():
        with set_current_vllm_config(vllm_config):
            fused_marlin_moe(a, w1.qweight, w2.qweight, None, None, w1.scales,
                             w2.scales, topk_weights, topk_ids,
                             quant_type_id=scalar_types.float4_e2m1f.id,
                             global_num_experts=experts)

    return {'deep_gemm': deep_gemm, 'cublas': cublas, 'marlin': marlin}, dgu


def grids(fn):
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    path = '/tmp/smcut_grid_trace.json'
    prof.export_chrome_trace(path)
    found = {}
    for e in json.load(open(path))['traceEvents']:
        if e.get('cat') == 'kernel':
            name = e['name']
            if any(s in name for s in ('deep_gemm', 'nvjet', 'Marlin', 'gemm')):
                found[name[:60]] = e['args'].get('grid')
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--spin-ctas', type=int, default=4)
    parser.add_argument('--spin-smem-kb', type=int, default=200)
    parser.add_argument('--reserves', default='0,4,5')
    parser.add_argument('--iters', type=int, default=20)
    parser.add_argument('--cublas', choices=('lt', 'handle'), default='handle')
    args = parser.parse_args()
    torch.cuda.set_device(0)
    total = torch.cuda.get_device_properties(0).multi_processor_count
    spin = load_inline(name='smcut_spinner_dev', cpp_sources=SPIN_CPP, cuda_sources=SPIN_SRC,
                       functions=['spin_start', 'spin_stop'], verbose=False)
    cases, dgu = build_cases()
    reserves = [int(r) for r in args.reserves.split(',')]

    cublas_lib = ctypes.CDLL('libcublas.so.13')
    if args.cublas == 'lt':
        torch.backends.cuda.preferred_blas_library('cublaslt')

    def configure(reserve):
        dgu.set_num_sms((total - reserve) & ~1)
        if args.cublas == 'lt':
            torch._C._set_sm_carveout_experimental(reserve if reserve else None)
        else:
            handle = ctypes.c_void_p(torch.cuda.current_blas_handle())
            assert cublas_lib.cublasSetSmCountTarget(
                handle, ctypes.c_int(total - reserve if reserve else 0)) == 0
        os.environ['SMCUT_MARLIN_RESERVE'] = str(reserve)

    for reserve in reserves:
        configure(reserve)
        for name, fn in cases.items():
            fn()
        torch.cuda.synchronize()
        print(f'grids reserve={reserve}:', json.dumps(grids(lambda: [f() for f in cases.values()])),
              flush=True)

    rows = []
    for spinning in (False, True):
        for reserve in reserves:
            configure(reserve)
            if spinning:
                rc = spin.spin_start(args.spin_ctas, 256, args.spin_smem_kb * 1024)
                assert rc == 0, rc
            row = {'spinner': spinning, 'reserve': reserve}
            for name, fn in cases.items():
                row[name] = round(time_ms(fn, args.iters), 3)
            if spinning:
                spin.spin_stop()
            rows.append(row)
            print(json.dumps(row), flush=True)
    configure(0)
    print(f'total_sms={total} spin_ctas={args.spin_ctas} spin_smem_kb={args.spin_smem_kb} '
          f'cublas={args.cublas} (DeepGEMM num_sms rounded down to even)', flush=True)


if __name__ == '__main__':
    main()
