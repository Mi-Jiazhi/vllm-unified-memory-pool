#!/usr/bin/env python
"""Background bulk P2P sender: the P/D handoff stand-in for contention tests.

Streams large GPU-to-GPU transfers while another process (the peer-fetch
persistent-engine benchmark) issues small page fetches over the same link,
so the mutual interference can be measured.

  --mode ce: cudaMemcpyPeerAsync streams (tensor.copy_ p2p), the copy-engine
             path the NIXL handoff shows up as in traces.
  --mode sm: an SM-based STG.128 write-flood kernel, the saturating upper
             bound of SM-generated link traffic.

Reports achieved GB/s every --report-s seconds. Runs for --duration seconds.
"""

from __future__ import annotations

import argparse
import threading
import time

import torch
from torch.utils.cpp_extension import load_inline

CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#define CHECK_CUDA(call)                                                    \
  do {                                                                      \
    cudaError_t _e = (call);                                                \
    TORCH_CHECK(_e == cudaSuccess, "CUDA error: ", cudaGetErrorString(_e)); \
  } while (0)

// SM write flood: each CTA writes pattern data into its rotating slice of
// the peer GPU, 16B per thread per round.
__global__ void sm_flood_kernel(uint8_t* __restrict__ dst, size_t bytes,
                                int rotations, int iters) {
  const uint32_t tid = threadIdx.x;
  const size_t region = static_cast<size_t>(bytes) * rotations;
  const size_t base = static_cast<size_t>(blockIdx.x) * region;
  const uint4 v = make_uint4(tid, tid + 1, tid + 2, tid + 3);
  for (int it = 0; it < iters; ++it) {
    uint8_t* chunk = dst + base + static_cast<size_t>(it % rotations) * bytes;
    for (size_t i = tid * 16; i < bytes; i += blockDim.x * 16) {
      *reinterpret_cast<uint4*>(chunk + i) = v;
    }
  }
}

void run_sm_flood(int64_t dst_ptr, int64_t src_dev, int64_t dst_dev,
                  int64_t chunk_bytes, int64_t ctas, int64_t rotations,
                  int64_t iters) {
  const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(src_dev));
  if (src_dev != dst_dev) {
    int can = 0;
    CHECK_CUDA(cudaDeviceCanAccessPeer(&can, static_cast<int>(src_dev),
                                       static_cast<int>(dst_dev)));
    if (can) {
      const cudaError_t st =
          cudaDeviceEnablePeerAccess(static_cast<int>(dst_dev), 0);
      TORCH_CHECK(st == cudaSuccess || st == cudaErrorPeerAccessAlreadyEnabled,
                  "peer access failed: ", cudaGetErrorString(st));
      cudaGetLastError();
    } else {
      TORCH_CHECK(false, "no peer access between ", src_dev, " and ", dst_dev);
    }
  }
  sm_flood_kernel<<<static_cast<int>(ctas), 256, 0,
                   c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<uint8_t*>(dst_ptr),
      static_cast<size_t>(chunk_bytes), static_cast<int>(rotations),
      static_cast<int>(iters));
  CHECK_CUDA(cudaGetLastError());
}
"""

CPP_SRC = """
void run_sm_flood(int64_t dst_ptr, int64_t src_dev, int64_t dst_dev,
                  int64_t chunk_bytes, int64_t ctas, int64_t rotations,
                  int64_t iters);
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src-device", type=int, default=0)
    parser.add_argument("--dst-device", type=int, default=1)
    parser.add_argument("--mode", choices=("ce", "sm"), default="ce")
    parser.add_argument("--streams", type=int, default=1,
                        help="ce mode: concurrent cudaMemcpyPeer streams")
    parser.add_argument("--ctas", type=int, default=64,
                        help="sm mode: flood CTAs")
    parser.add_argument("--chunk-mb", type=float, default=64.0)
    parser.add_argument("--duration", type=float, default=120.0)
    parser.add_argument("--report-s", type=float, default=2.0)
    args = parser.parse_args()

    chunk = int(args.chunk_mb * (1 << 20))
    src_dev = torch.device(f"cuda:{args.src_device}")
    dst_dev = torch.device(f"cuda:{args.dst_device}")
    total_moved = [0]

    if args.mode == "ce":
        srcs = [torch.zeros(chunk, dtype=torch.uint8, device=src_dev)
                for _ in range(args.streams)]
        dsts = [torch.zeros(chunk, dtype=torch.uint8, device=dst_dev)
                for _ in range(args.streams)]
        streams = [torch.cuda.Stream(device=src_dev)
                   for _ in range(args.streams)]
        stop = time.perf_counter() + args.duration

        def worker(i: int) -> None:
            moved = 0
            # Warm one copy so allocator/peer setup settles before timing.
            with torch.cuda.stream(streams[i]):
                dsts[i].copy_(srcs[i], non_blocking=True)
            streams[i].synchronize()
            while time.perf_counter() < stop:
                for _ in range(4):
                    with torch.cuda.stream(streams[i]):
                        dsts[i].copy_(srcs[i], non_blocking=True)
                    moved += chunk
                streams[i].synchronize()
                total_moved[0] += moved
                moved = 0

        threads = [threading.Thread(target=worker, args=(i,), daemon=True)
                   for i in range(args.streams)]
        for t in threads:
            t.start()
        window = [0, time.perf_counter()]
        while time.perf_counter() < stop:
            time.sleep(args.report_s)
            now = time.perf_counter()
            moved = total_moved[0]
            gbs = (moved - window[0]) / (now - window[1]) / 1e9
            print(f"[sender] ce streams={args.streams} "
                  f"chunk={args.chunk_mb}MB: {gbs:.1f} GB/s", flush=True)
            window = [moved, now]
    else:
        ext = load_inline(
            name="ukv_bulk_flood",
            cpp_sources=[CPP_SRC],
            cuda_sources=[CUDA_SRC],
            functions=["run_sm_flood"],
            extra_cuda_cflags=["-O3"],
            build_directory="/tmp/ukv_bulk_flood_build",
            verbose=False,
        )
        rotations = max(2, min(64, (256 << 20) // chunk))
        total_bytes = chunk * rotations * args.ctas
        dst = torch.zeros(total_bytes, dtype=torch.uint8, device=dst_dev)
        # Queue every launch up front so the stream executes them
        # back-to-back with no host-side gaps: a continuously saturated link
        # for the whole --duration window (what a sustained handoff looks
        # like to the concurrent fetch engine).
        per_cta_rate = 23e9  # B/s, measured STG.128 remote write rate
        iters = max(1, int(0.5 * per_cta_rate / chunk))
        launches = max(1, int(args.duration / 0.5))
        t0 = time.perf_counter()
        for _ in range(launches):
            ext.run_sm_flood(int(dst.data_ptr()), args.src_device,
                             args.dst_device, chunk, args.ctas, rotations,
                             iters)
        torch.cuda.synchronize(args.src_device)
        dt = time.perf_counter() - t0
        moved = chunk * args.ctas * iters * launches
        print(f"[sender] sm ctas={args.ctas} chunk={args.chunk_mb}MB: "
              f"{moved / dt / 1e9:.1f} GB/s sustained over {dt:.1f}s "
              f"(total {moved / 1e9:.1f} GB)", flush=True)


if __name__ == "__main__":
    main()
