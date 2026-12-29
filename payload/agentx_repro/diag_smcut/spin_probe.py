"""Diagnostics only: which spinner property slows an unrelated DeepGEMM call."""
import json
import sys

import torch
from torch.utils.cpp_extension import load_inline

sys.path.insert(0, '/dockerdata/vllm-unified-memory-pool')

SRC = r"""
#include <cuda_runtime.h>
#include <torch/extension.h>

__global__ void spin_kernel(const volatile int* stop, int poll_every) {
  extern __shared__ int smem[];
  unsigned int i = 0;
  while (true) {
    for (int k = 0; k < poll_every; ++k) smem[threadIdx.x] = (int)(i++);
    if (stop[0] != 0) return;
  }
}

static int* g_host = nullptr;
static int* g_dev = nullptr;
static cudaStream_t g_stream, g_ctl;

int64_t start(int64_t ctas, int64_t threads, int64_t smem, bool host_flag, int64_t poll_every) {
  if (g_host == nullptr) {
    cudaHostAlloc(&g_host, sizeof(int), cudaHostAllocMapped);
    cudaMalloc(&g_dev, sizeof(int));
    cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking);
    cudaStreamCreateWithFlags(&g_ctl, cudaStreamNonBlocking);
  }
  *((volatile int*)g_host) = 0;
  cudaMemsetAsync(g_dev, 0, sizeof(int), g_ctl);
  cudaStreamSynchronize(g_ctl);
  int* host_dev = nullptr;
  cudaHostGetDevicePointer(&host_dev, g_host, 0);
  cudaFuncSetAttribute(spin_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  spin_kernel<<<(int)ctas, (int)threads, (size_t)smem, g_stream>>>(host_flag ? host_dev : g_dev, (int)poll_every);
  return (int64_t)cudaGetLastError();
}

void stop() {
  *((volatile int*)g_host) = 1;
  int one = 1;
  cudaMemcpyAsync(g_dev, &one, sizeof(int), cudaMemcpyHostToDevice, g_ctl);
  cudaStreamSynchronize(g_ctl);
  cudaStreamSynchronize(g_stream);
}
"""
CPP = ('int64_t start(int64_t ctas, int64_t threads, int64_t smem, bool host_flag, int64_t poll_every);\n'
       'void stop();')


def main():
    torch.cuda.set_device(0)
    ext = load_inline(name='smcut_spin_probe', cpp_sources=CPP, cuda_sources=SRC,
                      functions=['start', 'stop'], verbose=False)
    from vllm.utils import deep_gemm as dgu
    from vllm.third_party.deep_gemm.utils.math import (per_block_cast_to_fp8,
                                                       per_token_cast_to_fp8)
    m, n, k = 8192, 7168, 4096
    a = per_token_cast_to_fp8(torch.randn(m, k, device='cuda', dtype=torch.bfloat16), use_ue8m0=False)
    b = per_block_cast_to_fp8(torch.randn(n, k, device='cuda', dtype=torch.bfloat16), use_ue8m0=False)
    out = torch.empty(m, n, device='cuda', dtype=torch.bfloat16)
    for sms in (78, 74):
        dgu.set_num_sms(sms)
        dgu.fp8_gemm_nt(a, b, out)
    torch.cuda.synchronize()

    def bench(sms):
        dgu.set_num_sms(sms)
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for _ in range(3):
            dgu.fp8_gemm_nt(a, b, out)
        s.record()
        for _ in range(20):
            dgu.fp8_gemm_nt(a, b, out)
        e.record()
        e.synchronize()
        return round(s.elapsed_time(e) / 20, 3)

    print(json.dumps({'spinner': None, 'dg78': bench(78), 'dg74': bench(74)}), flush=True)
    configs = [
        (4, 256, 200, True, 4096), (4, 256, 200, False, 4096), (4, 256, 200, False, 1),
        (1, 256, 200, False, 4096), (4, 32, 200, False, 4096), (4, 256, 0, False, 4096),
    ]
    for ctas, threads, smem_kb, host_flag, poll in configs:
        assert ext.start(ctas, threads, smem_kb * 1024, host_flag, poll) == 0
        row = {'ctas': ctas, 'threads': threads, 'smem_kb': smem_kb, 'host_flag': host_flag,
               'poll_every': poll, 'dg78': bench(78), 'dg74': bench(74)}
        ext.stop()
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
