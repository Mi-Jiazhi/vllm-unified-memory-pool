"""Diagnostics only: mimic a resident busy-polling copy engine on some GPUs.

Launches one persistent kernel per visible GPU with SPIN_CTAS CTAs that each
take SPIN_SMEM_KB of dynamic shared memory and spin on a device-memory flag,
checking a host-mapped stop flag every few thousand polls. SIGTERM / SIGINT
set the stop flag, wait for the kernels to retire and exit cleanly (killing a
client with a running kernel can take the whole MPS server down).
Usage: CUDA_VISIBLE_DEVICES=0,1,2,3 python spinner.py
"""
import os
import signal
import sys
import time

import torch
from torch.utils.cpp_extension import load_inline

CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <torch/extension.h>

__global__ void spin_kernel(const volatile int* dev_flag, const volatile int* host_stop) {
  extern __shared__ int smem[];
  unsigned int i = 0;
  while (true) {
    for (int k = 0; k < 4096; ++k) {
      if (dev_flag[0] != 0) return;
      smem[threadIdx.x] = (int)(i++);
    }
    if (host_stop[0] != 0) return;
  }
}

static std::vector<int*> g_host;

int64_t launch(int64_t device, int64_t ctas, int64_t threads, int64_t smem_bytes) {
  cudaSetDevice((int)device);
  int* host_stop = nullptr;
  cudaHostAlloc(&host_stop, sizeof(int), cudaHostAllocMapped);
  *host_stop = 0;
  int* host_dev = nullptr;
  cudaHostGetDevicePointer(&host_dev, host_stop, 0);
  int* dev_flag = nullptr;
  cudaMalloc(&dev_flag, sizeof(int));
  cudaMemset(dev_flag, 0, sizeof(int));
  cudaFuncSetAttribute(spin_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
  cudaStream_t stream;
  cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
  spin_kernel<<<(int)ctas, (int)threads, (size_t)smem_bytes, stream>>>(dev_flag, host_dev);
  g_host.push_back(host_stop);
  return (int64_t)cudaGetLastError();
}

void stop_all() {
  for (int* p : g_host) *((volatile int*)p) = 1;
  int n = 0;
  cudaGetDeviceCount(&n);
  for (int d = 0; d < n; ++d) { cudaSetDevice(d); cudaDeviceSynchronize(); }
}
"""
CPP_SRC = "int64_t launch(int64_t device, int64_t ctas, int64_t threads, int64_t smem_bytes);\nvoid stop_all();"

ext = load_inline(name='ukv_spinner', cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                  functions=['launch', 'stop_all'], verbose=False,
                  build_directory=os.environ.get('SPIN_BUILD_DIR') or None)
ctas = int(os.environ.get('SPIN_CTAS', '4'))
threads = int(os.environ.get('SPIN_THREADS', '256'))
smem = int(os.environ.get('SPIN_SMEM_KB', '200')) * 1024
for device in range(torch.cuda.device_count()):
    rc = ext.launch(device, ctas, threads, smem)
    print(f'spinner device {device}: {ctas} CTAs x {threads} threads, {smem // 1024} KB smem, rc={rc}', flush=True)

stopping = []
signal.signal(signal.SIGTERM, lambda *_: stopping.append(1))
signal.signal(signal.SIGINT, lambda *_: stopping.append(1))
while not stopping:
    time.sleep(0.5)
ext.stop_all()
print('spinner stopped cleanly', flush=True)
sys.exit(0)
