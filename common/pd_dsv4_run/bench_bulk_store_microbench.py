#!/usr/bin/env python
"""Isolate the TMA bulk data path between SMEM and global memory.

Three kernels answer three questions:

  store   (default): smem -> remote global with cp.async.bulk. With
          --issue-threads 1 this is the single-SM TMA store capability as a
          function of op size and outstanding-op depth (--splits).
  --stg:  plain STG.128 stores from 128 threads; the single-SM baseline
          without any TMA involvement.
  --copy-loop: bulk load (local global -> smem, mbarrier) + bulk store
          (smem -> remote) per op -- the exact op pair the peer-fetch
          persistent engine issues per page, measuring the per-SM TMA
          engine's serial load+store ceiling.

Destinations rotate over a region well beyond L2 so repeated writes are not
absorbed by the destination cache.
"""

from __future__ import annotations

import argparse

import torch
from torch.utils.cpp_extension import load_inline

CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define CHECK_CUDA(call)                                                    \
  do {                                                                      \
    cudaError_t _e = (call);                                                \
    TORCH_CHECK(_e == cudaSuccess, "CUDA error: ", cudaGetErrorString(_e)); \
  } while (0)

// ---------------------------------------------------------------------------
// smem -> global bulk store, SPLITS buffers in flight
// ---------------------------------------------------------------------------
template <int SPLITS>
__global__ void bulk_store_kernel(uint8_t* __restrict__ dst,
                                  uint32_t chunk_bytes, int rotations,
                                  int iters, int issue_threads,
                                  int interleave,
                                  uint64_t* __restrict__ out_cycles) {
  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t tid = threadIdx.x;
  const uint32_t total = chunk_bytes * SPLITS;
  const size_t region = static_cast<size_t>(total) * rotations;
  for (uint32_t i = tid; i < total; i += blockDim.x) {
    smem[i] = static_cast<uint8_t>(blockIdx.x + i);
  }
  __syncthreads();
  if (static_cast<int>(tid) >= issue_threads) {
    return;
  }
  const int nctas = gridDim.x;
  uint64_t t0 = clock64();
  for (int it = 0; it < iters; ++it) {
    size_t base;
    if (interleave != 0) {
      // All CTAs interleave their chunks inside one shared ring, mirroring
      // the engine's compact staging slots.
      const size_t ring = static_cast<size_t>(rotations) * nctas * chunk_bytes;
      base = (static_cast<size_t>(it) * nctas + blockIdx.x) * chunk_bytes;
      if (base >= ring) {
        base %= ring;
        base = base / chunk_bytes * chunk_bytes;
      }
    } else {
      base = static_cast<size_t>(blockIdx.x) * region +
             static_cast<size_t>(it % rotations) * total;
    }
#pragma unroll
    for (int b = 0; b < SPLITS; ++b) {
      const uint32_t smem_addr = static_cast<uint32_t>(
          __cvta_generic_to_shared(smem + b * chunk_bytes));
      asm volatile(
          "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(
              dst + base + b * chunk_bytes),
          "r"(smem_addr), "r"(chunk_bytes)
          : "memory");
      asm volatile("cp.async.bulk.commit_group;");
    }
    if constexpr (SPLITS > 1) {
      // Leave the newest SPLITS-1 groups in flight; the oldest buffer is
      // retired and reusable next iteration.
      if constexpr (SPLITS - 1 == 1) {
        asm volatile("cp.async.bulk.wait_group 1;");
      } else if constexpr (SPLITS - 1 == 3) {
        asm volatile("cp.async.bulk.wait_group 3;");
      } else if constexpr (SPLITS - 1 == 7) {
        asm volatile("cp.async.bulk.wait_group 7;");
      } else if constexpr (SPLITS - 1 == 15) {
        asm volatile("cp.async.bulk.wait_group 15;");
      } else if constexpr (SPLITS - 1 == 23) {
        asm volatile("cp.async.bulk.wait_group 23;");
      }
    } else {
      asm volatile("cp.async.bulk.wait_group 0;");
    }
  }
  asm volatile("cp.async.bulk.wait_group 0;");
  __syncthreads();
  if (tid == 0) {
    out_cycles[blockIdx.x] = clock64() - t0;
  }
}

// ---------------------------------------------------------------------------
// plain STG.128 stores from all threads (no TMA)
// ---------------------------------------------------------------------------
__global__ void stg_store_kernel(uint8_t* __restrict__ dst,
                                 uint32_t chunk_bytes, int rotations, int iters,
                                 uint64_t* __restrict__ out_cycles) {
  const uint32_t tid = threadIdx.x;
  const size_t region = static_cast<size_t>(chunk_bytes) * rotations;
  const uint4 v = make_uint4(tid, tid + 1, tid + 2, tid + 3);
  uint64_t t0 = clock64();
  for (int it = 0; it < iters; ++it) {
    const size_t offset = static_cast<size_t>(blockIdx.x) * region +
                          static_cast<size_t>(it % rotations) * chunk_bytes;
    for (uint32_t i = tid * 16u; i < chunk_bytes; i += blockDim.x * 16u) {
      *reinterpret_cast<uint4*>(dst + offset + i) = v;
    }
  }
  __syncthreads();
  if (tid == 0) {
    out_cycles[blockIdx.x] = clock64() - t0;
  }
}

// ---------------------------------------------------------------------------
// per-op pair: bulk load global->smem (mbarrier) + bulk store smem->global.
// Thread 0 issues everything, mirroring the peer-fetch engine's mode-3 loop.
// ---------------------------------------------------------------------------
__device__ __forceinline__ bool mbar_try_wait(uint64_t* mbar, uint32_t parity) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  uint32_t done;
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\n"
      "selp.b32 %0, 1, 0, p;\n"
      "}\n"
      : "=r"(done)
      : "r"(addr), "r"(parity));
  return done != 0u;
}

// Leave at most n store groups in flight. The operand must be an immediate,
// so a runtime depth needs this ladder; the caller rounds down to a supported
// value, which only ever makes the WAR guarantee stronger.
__device__ __forceinline__ void wait_store_groups(int n) {
  if (n >= 23) asm volatile("cp.async.bulk.wait_group 23;");
  else if (n >= 15) asm volatile("cp.async.bulk.wait_group 15;");
  else if (n >= 7) asm volatile("cp.async.bulk.wait_group 7;");
  else if (n >= 3) asm volatile("cp.async.bulk.wait_group 3;");
  else if (n >= 1) asm volatile("cp.async.bulk.wait_group 1;");
  else asm volatile("cp.async.bulk.wait_group 0;");
}

template <int SPLITS>
__global__ void bulk_copy_loop_kernel(uint8_t* __restrict__ dst,
                                      const uint8_t* __restrict__ src,
                                      uint32_t chunk_bytes, int rotations,
                                      int iters, int store_depth,
                                      uint64_t* __restrict__ out_cycles) {
  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t slot_pitch = (chunk_bytes + 127u) & ~127u;
  uint8_t* const bufs = smem;
  uint64_t* const mbars =
      reinterpret_cast<uint64_t*>(smem + SPLITS * slot_pitch);
  if (threadIdx.x != 0) {
    return;
  }
  for (int b = 0; b < SPLITS; ++b) {
    const uint32_t addr =
        static_cast<uint32_t>(__cvta_generic_to_shared(&mbars[b]));
    asm volatile("mbarrier.init.shared.b64 [%0], 1;" ::"r"(addr));
  }
  __syncthreads();
  uint32_t phase[24];
  for (int b = 0; b < SPLITS; ++b) {
    phase[b] = 0u;
  }
  uint64_t t0 = clock64();
  for (int it = 0; it < iters; ++it) {
    const size_t offset =
        static_cast<size_t>(it % rotations) * chunk_bytes;
    for (int b = 0; b < SPLITS; ++b) {
      const uint32_t mbar_addr =
          static_cast<uint32_t>(__cvta_generic_to_shared(&mbars[b]));
      const uint32_t smem_addr = static_cast<uint32_t>(
          __cvta_generic_to_shared(bufs + b * slot_pitch));
      asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;"
                   ::"r"(mbar_addr), "r"(chunk_bytes));
      asm volatile(
          "cp.async.bulk.shared::cluster.global"
          ".mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(smem_addr),
          "l"(src + offset + b * chunk_bytes), "r"(chunk_bytes), "r"(mbar_addr)
          : "memory");
    }
    for (int b = 0; b < SPLITS; ++b) {
      while (!mbar_try_wait(&mbars[b], phase[b])) {
        __nanosleep(8);
      }
      phase[b] ^= 1u;
      const uint32_t smem_addr = static_cast<uint32_t>(
          __cvta_generic_to_shared(bufs + b * slot_pitch));
      asm volatile(
          "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(
              dst + offset + b * chunk_bytes),
          "r"(smem_addr), "r"(chunk_bytes)
          : "memory");
      asm volatile("cp.async.bulk.commit_group;");
      // store_depth groups stay in flight, so the store side is paced
      // independently of the load ring depth (SPLITS). As in any single-ring
      // pipeline the newest store may still be in flight when its slot is
      // reloaded next iteration; this bench times issue rates only.
      wait_store_groups(store_depth);
    }
  }
  asm volatile("cp.async.bulk.wait_group 0;");
  __syncthreads();
  out_cycles[blockIdx.x] = clock64() - t0;
}

// ---------------------------------------------------------------------------
// launchers
// ---------------------------------------------------------------------------
static void enable_peer(int64_t dst_dev, int64_t src_dev) {
  if (dst_dev == src_dev) {
    return;
  }
  int can = 0;
  CHECK_CUDA(cudaDeviceCanAccessPeer(&can, static_cast<int>(src_dev),
                                     static_cast<int>(dst_dev)));
  if (!can) {
    TORCH_CHECK(false, "no peer access between ", src_dev, " and ", dst_dev);
  }
  const cudaError_t st =
      cudaDeviceEnablePeerAccess(static_cast<int>(dst_dev), 0);
  TORCH_CHECK(st == cudaSuccess || st == cudaErrorPeerAccessAlreadyEnabled,
              "peer access failed: ", cudaGetErrorString(st));
  cudaGetLastError();
}

void run_bench(int64_t dst_ptr, int64_t dst_dev, int64_t src_dev,
               int64_t chunk_bytes, int64_t splits, int64_t ctas,
               int64_t rotations, int64_t iters, int64_t issue_threads,
               int64_t use_stg, torch::Tensor out_cycles) {
  const int interleave = (use_stg == 3) ? 1 : 0;
  const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(src_dev));
  enable_peer(dst_dev, src_dev);
  auto* dst = reinterpret_cast<uint8_t*>(dst_ptr);
  auto* cycles = out_cycles.data_ptr<uint64_t>();
  if (use_stg == 1) {
    stg_store_kernel<<<static_cast<int>(ctas), 128, 0,
                       c10::cuda::getCurrentCUDAStream()>>>(
        dst, static_cast<uint32_t>(chunk_bytes), static_cast<int>(rotations),
        static_cast<int>(iters), cycles);
    CHECK_CUDA(cudaGetLastError());
    return;
  }
  const uint32_t chunk = static_cast<uint32_t>(chunk_bytes);
  const int rot = static_cast<int>(rotations);
  const int n_iters = static_cast<int>(iters);
  const size_t smem = static_cast<size_t>(chunk_bytes) * splits;
  constexpr int kThreads = 128;
#define LAUNCH(SPLITS)                                                   \
  do {                                                                   \
    CHECK_CUDA(cudaFuncSetAttribute(                                     \
        reinterpret_cast<const void*>(&bulk_store_kernel<SPLITS>),       \
        cudaFuncAttributeMaxDynamicSharedMemorySize,                     \
        static_cast<int>(smem)));                                        \
    bulk_store_kernel<SPLITS>                                            \
        <<<static_cast<int>(ctas), kThreads, smem,                       \
           c10::cuda::getCurrentCUDAStream()>>>(                          \
            dst, chunk, rot, n_iters, static_cast<int>(issue_threads),   \
            interleave, cycles);                                          \
    CHECK_CUDA(cudaGetLastError());                                      \
  } while (0)
  switch (splits) {
    case 1: LAUNCH(1); break;
    case 2: LAUNCH(2); break;
    case 4: LAUNCH(4); break;
    case 8: LAUNCH(8); break;
    case 16: LAUNCH(16); break;
    case 24: LAUNCH(24); break;
    default: TORCH_CHECK(false, "unsupported splits ", splits);
  }
#undef LAUNCH
}

void run_copy_loop(int64_t dst_ptr, int64_t src_ptr, int64_t dst_dev,
                   int64_t src_dev, int64_t chunk_bytes, int64_t splits,
                   int64_t ctas, int64_t rotations, int64_t iters,
                   int64_t store_depth, torch::Tensor out_cycles) {
  const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(src_dev));
  enable_peer(dst_dev, src_dev);
  auto* dst = reinterpret_cast<uint8_t*>(dst_ptr);
  auto* src = reinterpret_cast<const uint8_t*>(src_ptr);
  auto* cycles = out_cycles.data_ptr<uint64_t>();
  const uint32_t chunk = static_cast<uint32_t>(chunk_bytes);
  const int rot = static_cast<int>(rotations);
  const int n_iters = static_cast<int>(iters);
  const size_t pitch =
      (static_cast<size_t>(chunk_bytes) + 127u) & ~size_t{127u};
  const size_t smem = static_cast<size_t>(splits) * pitch +
                      static_cast<size_t>(splits) * 8u;
  constexpr int kThreads = 128;
#define LAUNCH_COPY(SPLITS)                                              \
  do {                                                                   \
    CHECK_CUDA(cudaFuncSetAttribute(                                     \
        reinterpret_cast<const void*>(&bulk_copy_loop_kernel<SPLITS>),   \
        cudaFuncAttributeMaxDynamicSharedMemorySize,                     \
        static_cast<int>(smem)));                                        \
    bulk_copy_loop_kernel<SPLITS>                                        \
        <<<static_cast<int>(ctas), kThreads, smem,                       \
           c10::cuda::getCurrentCUDAStream()>>>(dst, src, chunk, rot,    \
                                                n_iters,                \
                                                static_cast<int>(       \
                                                    store_depth),       \
                                                cycles);                \
    CHECK_CUDA(cudaGetLastError());                                      \
  } while (0)
  switch (splits) {
    case 1: LAUNCH_COPY(1); break;
    case 2: LAUNCH_COPY(2); break;
    case 4: LAUNCH_COPY(4); break;
    case 8: LAUNCH_COPY(8); break;
    case 16: LAUNCH_COPY(16); break;
    case 24: LAUNCH_COPY(24); break;
    default: TORCH_CHECK(false, "unsupported splits ", splits);
  }
#undef LAUNCH_COPY
}
"""

CPP_SRC = """
void run_bench(int64_t dst_ptr, int64_t dst_dev, int64_t src_dev,
               int64_t chunk_bytes, int64_t splits, int64_t ctas,
               int64_t rotations, int64_t iters, int64_t issue_threads,
               int64_t use_stg, torch::Tensor out_cycles);
void run_copy_loop(int64_t dst_ptr, int64_t src_ptr, int64_t dst_dev,
                   int64_t src_dev, int64_t chunk_bytes, int64_t splits,
                   int64_t ctas, int64_t rotations, int64_t iters,
                   int64_t store_depth, torch::Tensor out_cycles);
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src-device", type=int, default=0)
    parser.add_argument("--dst-device", type=int, default=4)
    parser.add_argument("--iters", type=int, default=2000)
    parser.add_argument(
        "--configs",
        default="200704:1,9344:1,9344:8,9344:24",
        help="comma list of chunk_bytes:splits pairs",
    )
    parser.add_argument("--ctas-list", default="4,32")
    parser.add_argument("--issue-threads", type=int, default=1)
    parser.add_argument("--stg", action="store_true",
                        help="plain STG uint4 store baseline (no TMA)")
    parser.add_argument("--copy-loop", action="store_true",
                        help="bulk load + bulk store op pair per iteration")
    parser.add_argument("--store-depth", type=int, default=1,
                        help="copy-loop: store groups kept in flight "
                             "(rounded down to 0/1/3/7/15/23)")
    parser.add_argument("--interleave", action="store_true",
                        help="CTAs interleave chunks in one shared ring")
    args = parser.parse_args()

    ext = load_inline(
        name="ukv_bulk_store_microbench_v6",
        cpp_sources=[CPP_SRC],
        cuda_sources=[CUDA_SRC],
        functions=["run_bench", "run_copy_loop"],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        build_directory="/tmp/ukv_bulk_store_build",
        verbose=False,
    )

    chunk_configs = []
    for item in args.configs.split(","):
        chunk, splits = item.split(":")
        chunk_configs.append((int(chunk), int(splits)))

    ctas_list = [int(c) for c in args.ctas_list.split(",")]
    per_cta_bytes = max(c * s for c, s in chunk_configs)
    rotations = max(2, min(512, (64 << 20) // per_cta_bytes))
    total_bytes = per_cta_bytes * rotations * max(ctas_list)
    dst = torch.zeros(total_bytes, dtype=torch.uint8,
                      device=f"cuda:{args.dst_device}")
    src = (torch.zeros(total_bytes, dtype=torch.uint8,
                       device=f"cuda:{args.src_device}")
           if args.copy_loop else None)

    mode = (f"copy-loop(store_depth={args.store_depth})" if args.copy_loop else
            "stg" if args.stg else f"tma(issue={args.issue_threads})")
    print(f"microbench: kernel GPU {args.src_device} -> dst GPU "
          f"{args.dst_device} (remote={args.dst_device != args.src_device}), "
          f"mode={mode}, rotations={rotations}, "
          f"arena={total_bytes / 1e6:.0f} MB")

    torch.cuda.synchronize(args.src_device)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    print(f"{'chunk':>8} {'splits':>6} {'ctas':>5} {'GB/s':>8} {'us/op':>7}")
    for chunk, splits in chunk_configs:
        smem_needed = chunk * splits
        if args.copy_loop:
            smem_needed = splits * ((chunk + 127) & ~127) + splits * 8
        if not args.stg and smem_needed > 227 * 1024:
            print(f"{chunk:>8} {splits:>6} {'-':>5} skip: smem over 227KB")
            continue
        for ctas in ctas_list:
            cycles = torch.zeros(ctas, dtype=torch.uint64,
                                 device=args.src_device)
            # Warm up: the first launch of a config pays peer-mapping and
            # page-fault costs that halve the reported rate.
            for warm in range(2):
                if warm:
                    torch.cuda.synchronize(args.src_device)
                    start.record()
                if args.copy_loop:
                    ext.run_copy_loop(
                        int(dst.data_ptr()), int(src.data_ptr()),
                        args.dst_device, args.src_device,
                        chunk, splits, ctas, rotations, args.iters,
                        args.store_depth, cycles,
                    )
                else:
                    ext.run_bench(
                        int(dst.data_ptr()), args.dst_device, args.src_device,
                        chunk, splits, ctas, rotations, args.iters,
                        args.issue_threads,
                        3 if args.interleave else (1 if args.stg else 0),
                        cycles,
                    )
                if not warm:
                    torch.cuda.synchronize(args.src_device)
            end.record()
            end.synchronize()
            ms = start.elapsed_time(end)
            ops_per_iter = splits
            total = chunk * ops_per_iter * args.iters * ctas
            gbs = total / (ms * 1e-3) / 1e9
            cyc = cycles.float().mean().item()
            clock_ghz = (cyc / 1e9) / (ms * 1e-3)
            cycles_per_op = cyc / args.iters / ops_per_iter
            us_per_op = (cycles_per_op / (clock_ghz * 1e3)
                         if clock_ghz else 0.0)
            print(f"{chunk:>8} {splits:>6} {ctas:>5} {gbs:>8.1f} "
                  f"{us_per_op:>7.2f}")


if __name__ == "__main__":
    main()
