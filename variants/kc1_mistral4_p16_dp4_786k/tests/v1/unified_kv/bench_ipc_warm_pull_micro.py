#!/usr/bin/env python3
"""Gate 2.0 hardware probe + microbenchmark & bitwise verifier for Static Warm-Pull.

Runs on a single 8-GPU node (cuda:0 = Producer, cuda:4,5,6,7 = Decode TP4):
  1. Gate 2.0:
     - Query VMM & NVLS multicast granularities (MIN & RECOMMENDED).
     - Bind 4 x 43.15 GiB (Mistral-4 PP0 exact packed KV size: 46,335,484,160 B)
       VMM buffers on cuda:4..7 into a 4-GPU Hopper NVLS multicast object and
       map mc_va on all 4 Decode GPUs.
     - Verify NIXL/UCX register_memory(VRAM_SEG) compatibility on the VMM ptr.
  2. Microbenchmark + Bitwise verification:
     - 76,000 x 40,960 B (3.11 GB) discrete shuffled pages from cuda:0 -> cuda:4..7.
     - Variants (auto-detected from loaded extension):
         * baseline       : existing ipc_warm_pull_uniform (normal d4[j] = s4[j])
         * l2bypass       : ipc_warm_pull_uniform with l2_bypass=True (nc/cs + ILP4)
         * sharded_p2p    : TP4 sharded read + 4-peer IPC st.global.cs fanout
         * sharded_nvls   : TP4 sharded read + NVLS multimem.st hardware multicast
     - Foreground L2-resident GEMM interference test (32 MB weights inside 50 MB L2).
     - Host offset-table construction latency (NumPy baseline vs C++ builder).
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.util
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import torch

EXT_DIR = "/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k_ext"
TREE_DIR = "/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k"


def load_ext() -> Any:
    if EXT_DIR not in sys.path:
        sys.path.insert(0, EXT_DIR)
    so_files = sorted(Path(EXT_DIR).glob("unified_kv_peer_fetch*.so"))
    if not so_files:
        raise FileNotFoundError(f"No unified_kv_peer_fetch*.so found in {EXT_DIR}")
    spec = importlib.util.spec_from_file_location(
        "unified_kv_peer_fetch", str(so_files[0])
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    print(f"[ext] loaded {so_files[0]}")
    return mod


def enable_all_p2p(devs: list[int]) -> None:
    cudart = ctypes.CDLL("libcudart.so")
    cudart.cudaSetDevice.argtypes = [ctypes.c_int]
    cudart.cudaDeviceEnablePeerAccess.argtypes = [ctypes.c_int, ctypes.c_uint]
    for d in devs:
        torch.cuda.set_device(d)
        torch.cuda.init()
        _ = torch.empty(1, device=f"cuda:{d}")
    for src in devs:
        cudart.cudaSetDevice(src)
        for dst in devs:
            if src == dst:
                continue
            rc = cudart.cudaDeviceEnablePeerAccess(dst, 0)
            # 0 = success, 704 = cudaErrorPeerAccessAlreadyEnabled
            if rc not in (0, 704):
                print(f"[warn] cudaDeviceEnablePeerAccess({src}->{dst}) rc={rc}")
    torch.cuda.set_device(devs[0])


def query_mc_granularities_libcuda(num_devices: int) -> tuple[int, int]:
    """Query CU_MULTICAST_GRANULARITY_MINIMUM and RECOMMENDED via libcuda."""
    try:
        libcuda = ctypes.CDLL("libcuda.so.1")

        class CUmulticastObjectProp(ctypes.Structure):
            _fields_ = [
                ("numDevices", ctypes.c_uint),
                ("size", ctypes.c_size_t),
                ("handleTypes", ctypes.c_ulonglong),
                ("flags", ctypes.c_ulonglong),
            ]

        prop = CUmulticastObjectProp()
        prop.numDevices = num_devices
        prop.size = 2 * 1024 * 1024
        prop.handleTypes = 0x1  # CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
        prop.flags = 0

        min_g = ctypes.c_size_t(0)
        rec_g = ctypes.c_size_t(0)
        rc1 = libcuda.cuMulticastGetGranularity(
            ctypes.byref(min_g), ctypes.byref(prop), ctypes.c_int(0)
        )
        rc2 = libcuda.cuMulticastGetGranularity(
            ctypes.byref(rec_g), ctypes.byref(prop), ctypes.c_int(1)
        )
        return (
            int(min_g.value) if rc1 == 0 else -rc1,
            int(rec_g.value) if rc2 == 0 else -rc2,
        )
    except Exception as e:
        print(f"[gate20] libcuda granularity query failed: {e}")
        return -1, -1


def run_gate20(ext: Any, decode_devs: list[int], kv_bytes: int) -> dict[str, Any]:
    print("\n" + "=" * 72)
    print("GATE 2.0: 4-GPU 43.15 GiB VMM NVLS Multicast + NIXL/UCX Compatibility")
    print("=" * 72)
    res: dict[str, Any] = {
        "nvls_supported": {},
        "vmm_bind_ok": False,
        "mc_map_ok": False,
        "nixl_ucx_reg_ok": False,
    }
    for d in decode_devs:
        sup = bool(ext.nvls_supported(d))
        res["nvls_supported"][d] = sup
    print(f"[gate20] nvls_supported={res['nvls_supported']}")

    gran_ext = int(ext.vmm_staging_granularity(decode_devs[0], len(decode_devs)))
    mc_min, mc_rec = query_mc_granularities_libcuda(len(decode_devs))
    print(
        f"[gate20] granularity: ext={gran_ext / (1024**2):.2f} MiB, "
        f"CU_MC_MIN={mc_min / (1024**2):.2f} MiB, "
        f"CU_MC_REC={mc_rec / (1024**2):.2f} MiB"
    )

    vmm_tensors: list[torch.Tensor] = []
    alloc_bytes = 0
    mc_obj_id = 0
    mc_vas: dict[int, int] = {}
    t0 = time.perf_counter()
    try:
        for d in decode_devs:
            t, ab = ext.alloc_vmm_staging(kv_bytes, d, len(decode_devs))
            vmm_tensors.append(t)
            alloc_bytes = int(ab)
        t_alloc = (time.perf_counter() - t0) * 1e3
        overhead_mb = (alloc_bytes - kv_bytes) / (1024 * 1024)
        print(
            f"[gate20] alloc 4 x VMM ok: logical={kv_bytes:,} B "
            f"({kv_bytes / (1024**3):.2f} GiB), alloc={alloc_bytes:,} B "
            f"({alloc_bytes / (1024**3):.2f} GiB), overhead={overhead_mb:.2f} MiB, "
            f"time={t_alloc:.1f} ms"
        )
        res["alloc_overhead_mb"] = overhead_mb

        t1 = time.perf_counter()
        mc_obj_id, mc_fd = ext.nvls_create_multicast_and_add(alloc_bytes, decode_devs)
        os.close(int(mc_fd))
        for t in vmm_tensors:
            ext.nvls_bind_staging(mc_obj_id, int(t.data_ptr()))
        res["vmm_bind_ok"] = True
        t_bind = (time.perf_counter() - t1) * 1e3
        print(f"[gate20] nvls_create + bind 4 GPUs ok: time={t_bind:.1f} ms")

        t2 = time.perf_counter()
        # Note: existing ukv_nvls_map_multicast stores single producer_mc_va per obj_id
        # in single-process mode; let's check if mapping on each device works when
        # each device imports/maps or sequentially maps.
        # In multi-process vLLM, each Decode rank has its own process & own mc_obj_id!
        # In single-process test, let's verify creating per-device imported mc_obj_id
        # (which mirrors multi-process vLLM 1:1!).
        mc_obj_ids = [mc_obj_id]
        mc_vas[decode_devs[0]] = int(ext.nvls_map_multicast(mc_obj_id, decode_devs[0]))
        for d in decode_devs[1:]:
            fd_dup = int(ext.nvls_export_fd(mc_obj_id))
            # add_device=False because nvls_create_multicast_and_add already added all 4!
            sub_id = int(ext.nvls_import_multicast(fd_dup, alloc_bytes, d, False))
            os.close(fd_dup)
            mc_obj_ids.append(sub_id)
            mc_vas[d] = int(ext.nvls_map_multicast(sub_id, d))
        res["mc_map_ok"] = True
        t_map = (time.perf_counter() - t2) * 1e3
        print(
            f"[gate20] nvls_map_multicast on all 4 Decode GPUs ok: "
            f"time={t_map:.1f} ms, vas={[hex(mc_vas[d]) for d in decode_devs]}"
        )

        # Test NIXL/UCX register_memory on VMM pointer (cuda:4)
        print("[gate20] Testing NIXL/UCX register_memory on VMM pointer...")
        if TREE_DIR not in sys.path:
            sys.path.insert(0, TREE_DIR)
        os.environ.setdefault("NIXL_BACKEND", "UCX")
        os.environ.setdefault("UCX_NET_DEVICES", "bond1")
        try:
            from nixl._api import nixl_agent, nixl_agent_config

            cfg = nixl_agent_config(
                enable_prog_thread=True,
                num_threads=4,
                backends=["UCX"],
                capture_telemetry=True,
            )
            agent = nixl_agent(f"gate20_{uuid.uuid4().hex[:8]}", cfg)
            base_addr = int(vmm_tensors[0].data_ptr())
            descs = agent.get_reg_descs([(base_addr, kv_bytes, decode_devs[0], "")], "VRAM")
            reg_ret = agent.register_memory(descs, backends=["UCX"])
            print(f"[gate20] NIXL UCX register_memory(VRAM, 43.15 GiB VMM) SUCCEEDED! ret={reg_ret}")
            agent.deregister_memory(descs)
            res["nixl_ucx_reg_ok"] = True
        except Exception as exc:
            print(f"[gate20] NIXL UCX register_memory FAILED: {type(exc).__name__}: {exc}")
            res["nixl_ucx_reg_err"] = repr(exc)

        # Release imported & main mc objects
        for oid in reversed(mc_obj_ids):
            ext.nvls_release_multicast(oid)
    except Exception as exc:
        print(f"[gate20] FAILED during VMM/NVLS setup: {type(exc).__name__}: {exc}")
        res["error"] = repr(exc)
    finally:
        vmm_tensors.clear()
        torch.cuda.empty_cache()

    print(
        f"[gate20] SUMMARY: vmm_bind_ok={res['vmm_bind_ok']} "
        f"mc_map_ok={res['mc_map_ok']} nixl_ucx_reg_ok={res['nixl_ucx_reg_ok']} "
        f"overhead_mb={res.get('alloc_overhead_mb', -1):.2f}"
    )
    return res


def sha256_tensor_sample(t_u8: torch.Tensor) -> str:
    # Full SHA256 on GPU-copied bytes can take ~2s for 3GB; hash entire tensor via
    # fast GPU XOR/sum checksum + full CPU sha256 on 64MB strided slice, and also
    # run exact torch.equal against reference!
    h = hashlib.sha256()
    # Strided 64 MB sample across entire 3.1 GB buffer
    step = max(1, t_u8.numel() // (64 * 1024 * 1024))
    sample = t_u8[::step].cpu().numpy().tobytes()
    h.update(sample)
    return h.hexdigest()[:16]


def run_microbench(
    ext: Any,
    prod_dev: int,
    decode_devs: list[int],
    num_items: int,
    nbytes: int,
    ctas_list: list[int],
    variants: list[str],
    run_fg_test: bool = True,
) -> None:
    print("\n" + "=" * 72)
    print(
        f"MICROBENCH: prod=cuda:{prod_dev}, decode={decode_devs}, "
        f"items={num_items:,}, nbytes={nbytes:,} "
        f"({num_items * nbytes / 1e9:.3f} GB/req)"
    )
    print("=" * 72)

    total_bytes = num_items * nbytes
    # Add 2% slack & shuffled block indices to simulate realistic fragmented pages
    num_blocks = num_items + 2048
    buf_bytes = num_blocks * nbytes

    rng = np.random.default_rng(42)
    src_blocks = rng.permutation(num_blocks)[:num_items].astype(np.int64)
    dst_blocks = rng.permutation(num_blocks)[:num_items].astype(np.int64)
    src_offs_np = src_blocks * nbytes
    dst_offs_np = dst_blocks * nbytes

    # Allocate Producer buffer on prod_dev with deterministic pseudo-random bytes
    print(f"[setup] allocating producer {buf_bytes / 1e9:.2f} GB on cuda:{prod_dev}...")
    with torch.cuda.device(prod_dev):
        # Fast deterministic non-trivial pattern on GPU
        prod_i32 = torch.arange(buf_bytes // 4, dtype=torch.int32, device=f"cuda:{prod_dev}")
        prod_i32 = prod_i32.mul_(2654435761).bitwise_xor_(prod_i32 >> 13)
        prod_buf = prod_i32.view(torch.uint8)
        prod_ptr = int(prod_buf.data_ptr())
        # Compute ground truth rearranged buffer on prod_dev for exact torch.equal
        # Build ground truth directly on prod_dev by indexing blocks
        prod_2d = prod_buf.view(num_blocks, nbytes)
        src_idx_t = torch.from_numpy(src_blocks).to(f"cuda:{prod_dev}")
        dst_idx_t = torch.from_numpy(dst_blocks).to(f"cuda:{prod_dev}")
        ref_2d = torch.zeros_like(prod_2d)
        ref_2d[dst_idx_t] = prod_2d[src_idx_t]
        ref_flat = ref_2d.view(-1)
        ref_sha = sha256_tensor_sample(ref_flat)
        torch.cuda.synchronize(prod_dev)
    print(f"[setup] reference buffer built, sample_sha256={ref_sha}")

    # Allocate standard cudaMalloc decode buffers for baseline/l2bypass/sharded_p2p
    # (cudaDeviceEnablePeerAccess grants P2P access to cudaMalloc, not VMM).
    # For sharded_nvls, allocate VMM NVLS buffers separately (after or alongside).
    need_vmm = "sharded_nvls" in variants and hasattr(ext, "ipc_warm_pull_sharded_nvls")
    print(f"[setup] allocating 4 x standard decode buffers ({buf_bytes / 1e9:.2f} GB each)...")
    dec_bufs: list[torch.Tensor] = []
    dec_ptrs: list[int] = []
    for d in decode_devs:
        t = torch.zeros(buf_bytes, dtype=torch.uint8, device=f"cuda:{d}")
        dec_bufs.append(t)
        dec_ptrs.append(int(t.data_ptr()))

    vmm_bufs: list[torch.Tensor] = []
    mc_obj_ids: list[int] = []
    mc_vas: list[int] = []
    if need_vmm:
        print(f"[setup] allocating 4 x VMM NVLS decode buffers ({buf_bytes / 1e9:.2f} GB each)...")
        alloc_bytes = 0
        for d in decode_devs:
            t, ab = ext.alloc_vmm_staging(buf_bytes, d, len(decode_devs))
            vmm_bufs.append(t)
            alloc_bytes = int(ab)
        main_mc_id, mc_fd = ext.nvls_create_multicast_and_add(alloc_bytes, decode_devs)
        os.close(int(mc_fd))
        for t in vmm_bufs:
            ext.nvls_bind_staging(main_mc_id, int(t.data_ptr()))
        mc_obj_ids.append(main_mc_id)
        mc_vas.append(int(ext.nvls_map_multicast(main_mc_id, decode_devs[0])))
        for d in decode_devs[1:]:
            fd_dup = int(ext.nvls_export_fd(main_mc_id))
            sub_id = int(ext.nvls_import_multicast(fd_dup, alloc_bytes, d, False))
            os.close(fd_dup)
            mc_obj_ids.append(sub_id)
            mc_vas.append(int(ext.nvls_map_multicast(sub_id, d)))
        print(f"[setup] NVLS multicast ready: mc_vas={[hex(v) for v in mc_vas]}")

    # Offset tensors & streams per Decode GPU
    d_srcs = [torch.from_numpy(src_offs_np).to(f"cuda:{d}") for d in decode_devs]
    d_dsts = [torch.from_numpy(dst_offs_np).to(f"cuda:{d}") for d in decode_devs]
    warm_streams = [torch.cuda.Stream(device=d, priority=0) for d in decode_devs]

    # Foreground L2-sensitive workload on Decode GPUs (32 MB BF16 weight matrix fits in 50 MB L2!)
    # [128, 4096] @ [4096, 4096] -> weights = 33.55 MB (fits cleanly inside 50 MB L2!)
    fg_streams = [torch.cuda.Stream(device=d, priority=-1) for d in decode_devs]
    fg_a = [torch.randn((128, 4096), dtype=torch.bfloat16, device=f"cuda:{d}") for d in decode_devs]
    fg_b = [torch.randn((4096, 4096), dtype=torch.bfloat16, device=f"cuda:{d}") for d in decode_devs]
    fg_c = [torch.empty((128, 4096), dtype=torch.bfloat16, device=f"cuda:{d}") for d in decode_devs]

    # Calibrate clean foreground latency using GPU CUDA events over batches of 20 GEMMs
    # (zero CPU-GPU cudaStreamSynchronize overhead!)
    fg_batch = 20
    fg_clean_ms = 0.0
    if run_fg_test:
        for _ in range(10):
            for i, d in enumerate(decode_devs):
                with torch.cuda.device(d), torch.cuda.stream(fg_streams[i]):
                    torch.mm(fg_a[i], fg_b[i], out=fg_c[i])
        for d in decode_devs:
            torch.cuda.synchronize(d)
        ev_s = [torch.cuda.Event(enable_timing=True) for _ in decode_devs]
        ev_e = [torch.cuda.Event(enable_timing=True) for _ in decode_devs]
        for i, d in enumerate(decode_devs):
            with torch.cuda.device(d), torch.cuda.stream(fg_streams[i]):
                ev_s[i].record(fg_streams[i])
                for _ in range(fg_batch * 5):
                    torch.mm(fg_a[i], fg_b[i], out=fg_c[i])
                ev_e[i].record(fg_streams[i])
        for d in decode_devs:
            torch.cuda.synchronize(d)
        fg_clean_ms = float(np.mean([ev_s[i].elapsed_time(ev_e[i]) / (fg_batch * 5) for i in range(len(decode_devs))]))
        print(f"[fg-baseline] 32MB L2-resident BF16 GEMM clean GPU latency: {fg_clean_ms:.4f} ms/iter")

    # Optional done counter ring for sharded kernels (4 x 64 uint32 mapped/device)
    done_tensors = [
        torch.zeros(64, dtype=torch.int32, device=f"cuda:{d}") for d in decode_devs
    ]
    done_ptrs = [int(t.data_ptr()) for t in done_tensors]

    def launch_one(variant: str, ctas: int, slot: int = 0) -> None:
        if variant == "baseline":
            for i, d in enumerate(decode_devs):
                with torch.cuda.device(d), torch.cuda.stream(warm_streams[i]):
                    ext.ipc_warm_pull_uniform(
                        prod_ptr, dec_ptrs[i], d_srcs[i], d_dsts[i], nbytes, ctas
                    )
        elif variant == "l2bypass":
            for i, d in enumerate(decode_devs):
                with torch.cuda.device(d), torch.cuda.stream(warm_streams[i]):
                    ext.ipc_warm_pull_uniform(
                        prod_ptr, dec_ptrs[i], d_srcs[i], d_dsts[i], nbytes, ctas, True
                    )
        elif variant == "sharded_p2p":
            for i, d in enumerate(decode_devs):
                with torch.cuda.device(d), torch.cuda.stream(warm_streams[i]):
                    ext.ipc_warm_pull_sharded_p2p(
                        prod_ptr,
                        dec_ptrs,
                        d_srcs[i],
                        d_dsts[i],
                        nbytes,
                        i,
                        len(decode_devs),
                        ctas,
                        done_ptrs,
                        slot,
                    )
        elif variant == "sharded_nvls":
            for i, d in enumerate(decode_devs):
                with torch.cuda.device(d), torch.cuda.stream(warm_streams[i]):
                    ext.ipc_warm_pull_sharded_nvls(
                        prod_ptr,
                        mc_vas[i],
                        d_srcs[i],
                        d_dsts[i],
                        nbytes,
                        i,
                        len(decode_devs),
                        ctas,
                        done_ptrs,
                        slot,
                    )
        else:
            raise ValueError(f"Unknown variant: {variant}")

    def sync_decode() -> None:
        for i, d in enumerate(decode_devs):
            warm_streams[i].synchronize()

    for variant in variants:
        if variant == "l2bypass":
            # Check if ipc_warm_pull_uniform accepts 7th arg l2_bypass
            try:
                sig_ok = "l2_bypass" in (ext.ipc_warm_pull_uniform.__doc__ or "")
            except Exception:
                sig_ok = False
            if not sig_ok:
                print(f"\n[skip] variant={variant}: l2_bypass arg not in extension yet")
                continue
        if variant == "sharded_p2p" and not hasattr(ext, "ipc_warm_pull_sharded_p2p"):
            print(f"\n[skip] variant={variant}: ipc_warm_pull_sharded_p2p not in extension yet")
            continue
        if variant == "sharded_nvls" and not hasattr(ext, "ipc_warm_pull_sharded_nvls"):
            print(f"\n[skip] variant={variant}: ipc_warm_pull_sharded_nvls not in extension yet")
            continue

        for ctas in ctas_list:
            # 1. Zero decode buffers and verify bitwise correctness!
            target_bufs = vmm_bufs if variant == "sharded_nvls" else dec_bufs
            for i, d in enumerate(decode_devs):
                with torch.cuda.device(d):
                    target_bufs[i].zero_()
                    done_tensors[i].zero_()
                torch.cuda.synchronize(d)

            launch_one(variant, ctas, slot=0)
            sync_decode()

            all_match = True
            for i, d in enumerate(decode_devs):
                with torch.cuda.device(d):
                    # Copy ref to device d in chunks or compare on prod_dev to save VRAM
                    # Compare directly using peer copy into a 256MB chunk buffer!
                    chunk = 256 * 1024 * 1024
                    ok = True
                    for off in range(0, buf_bytes, chunk):
                        end = min(buf_bytes, off + chunk)
                        ref_slice = ref_flat[off:end].to(f"cuda:{d}")
                        if not torch.equal(target_bufs[i][off:end], ref_slice):
                            ok = False
                            break
                    sha = sha256_tensor_sample(target_bufs[i])
                    if not ok or sha != ref_sha:
                        all_match = False
                        print(
                            f"  [FAIL] variant={variant} ctas={ctas} dev=cuda:{d}: "
                            f"torch.equal={ok} sha={sha} vs ref={ref_sha}"
                        )
            done_vals = [int(t[0].item()) for t in done_tensors]
            done_str = f" done_cnt={done_vals}" if variant.startswith("sharded_") else ""
            print(
                f"\n[result] variant={variant:13s} ctas={ctas:2d} | "
                f"BITWISE={'PASS (0-bit err)' if all_match else 'FAIL'}{done_str}"
            )
            if not all_match:
                raise RuntimeError(f"Bitwise mismatch for {variant} ctas={ctas}!")

            # 2. Single-req latency (5 repeats after 1 warmup)
            launch_one(variant, ctas, slot=1)
            sync_decode()
            single_times: list[float] = []
            for rep in range(5):
                t0 = time.perf_counter()
                launch_one(variant, ctas, slot=2 + rep)
                sync_decode()
                single_times.append((time.perf_counter() - t0) * 1e3)
            s_med = float(np.median(single_times))
            bw_per_gpu = (total_bytes / 1e9) / (s_med / 1e3)
            print(
                f"  1-req  : median={s_med:6.2f} ms (min={min(single_times):.2f}, "
                f"max={max(single_times):.2f}) | eff_bw/GPU={bw_per_gpu:6.1f} GB/s"
            )

            # 3. 5-req back-to-back burst latency
            t0 = time.perf_counter()
            for r in range(5):
                launch_one(variant, ctas, slot=10 + r)
            sync_decode()
            burst5_ms = (time.perf_counter() - t0) * 1e3
            burst5_bw = (5 * total_bytes / 1e9) / (burst5_ms / 1e3)
            print(
                f"  5-burst: total={burst5_ms:6.2f} ms ({burst5_ms / 5:.2f} ms/req) "
                f"| eff_bw/GPU={burst5_bw:6.1f} GB/s"
            )

            # 4. Concurrent Foreground L2-resident GEMM interference during 5-req burst
            if run_fg_test:
                # Re-warm L2
                for _ in range(5):
                    for i, d in enumerate(decode_devs):
                        with torch.cuda.device(d), torch.cuda.stream(fg_streams[i]):
                            torch.mm(fg_a[i], fg_b[i], out=fg_c[i])
                for d in decode_devs:
                    torch.cuda.synchronize(d)

                # Launch 5-req burst on warm_streams, and immediately run fg GEMM batches
                # timed purely with GPU CUDA events while all warm_streams are active!
                for r in range(5):
                    launch_one(variant, ctas, slot=20 + r)
                warm_done_evs = [torch.cuda.Event() for _ in decode_devs]
                for i, d in enumerate(decode_devs):
                    with torch.cuda.device(d):
                        warm_done_evs[i].record(warm_streams[i])

                fg_batch_ms_list: list[float] = []
                ev_s = [torch.cuda.Event(enable_timing=True) for _ in decode_devs]
                ev_e = [torch.cuda.Event(enable_timing=True) for _ in decode_devs]
                while not any(ev.query() for ev in warm_done_evs):
                    for i, d in enumerate(decode_devs):
                        with torch.cuda.device(d), torch.cuda.stream(fg_streams[i]):
                            ev_s[i].record(fg_streams[i])
                            for _ in range(fg_batch):
                                torch.mm(fg_a[i], fg_b[i], out=fg_c[i])
                            ev_e[i].record(fg_streams[i])
                    for i in range(len(decode_devs)):
                        fg_streams[i].synchronize()
                    if not any(ev.query() for ev in warm_done_evs):
                        fg_batch_ms_list.append(
                            float(np.mean([ev_s[i].elapsed_time(ev_e[i]) / fg_batch for i in range(len(decode_devs))]))
                        )
                sync_decode()
                fg_busy_ms = float(np.median(fg_batch_ms_list)) if fg_batch_ms_list else fg_clean_ms
                degrad_pct = ((fg_busy_ms / fg_clean_ms) - 1.0) * 100.0
                print(
                    f"  FG-L2  : clean={fg_clean_ms:.4f} ms -> busy={fg_busy_ms:.4f} ms "
                    f"({degrad_pct:+5.1f}% across {len(fg_batch_ms_list)}x{fg_batch} GEMMs during 5-burst)"
                )

    for oid in reversed(mc_obj_ids):
        ext.nvls_release_multicast(oid)


def run_edge_case_tests(ext: Any, prod_dev: int, decode_devs: list[int]) -> None:
    """Test sharded kernels on edge cases: odd num_items, <4 items, unaligned nbytes."""
    has_p2p = hasattr(ext, "ipc_warm_pull_sharded_p2p")
    has_nvls = hasattr(ext, "ipc_warm_pull_sharded_nvls")
    if not (has_p2p or has_nvls):
        return
    print("\n" + "=" * 72)
    print("EDGE-CASE BITWISE VERIFICATION (odd items, <4 items, odd nbytes)")
    print("=" * 72)
    buf_bytes = 64 * 1024 * 1024  # 64 MB
    with torch.cuda.device(prod_dev):
        prod_buf = torch.randint(0, 256, (buf_bytes,), dtype=torch.uint8, device=f"cuda:{prod_dev}")
        prod_ptr = int(prod_buf.data_ptr())

    dec_bufs = []
    dec_ptrs = []
    for d in decode_devs:
        t = torch.zeros(buf_bytes, dtype=torch.uint8, device=f"cuda:{d}")
        dec_bufs.append(t)
        dec_ptrs.append(int(t.data_ptr()))

    vmm_bufs = []
    mc_obj_ids = []
    mc_vas = []
    if has_nvls:
        alloc_bytes = 0
        for d in decode_devs:
            t, ab = ext.alloc_vmm_staging(buf_bytes, d, len(decode_devs))
            vmm_bufs.append(t)
            alloc_bytes = int(ab)
        main_id, mc_fd = ext.nvls_create_multicast_and_add(alloc_bytes, decode_devs)
        os.close(int(mc_fd))
        for t in vmm_bufs:
            ext.nvls_bind_staging(main_id, int(t.data_ptr()))
        mc_obj_ids.append(main_id)
        mc_vas.append(int(ext.nvls_map_multicast(main_id, decode_devs[0])))
        for d in decode_devs[1:]:
            fd_dup = int(ext.nvls_export_fd(main_id))
            sub_id = int(ext.nvls_import_multicast(fd_dup, alloc_bytes, d, False))
            os.close(fd_dup)
            mc_obj_ids.append(sub_id)
            mc_vas.append(int(ext.nvls_map_multicast(sub_id, d)))

    done_tensors = [torch.zeros(64, dtype=torch.int32, device=f"cuda:{d}") for d in decode_devs]
    done_ptrs = [int(t.data_ptr()) for t in done_tensors]

    cases = [
        (1, 40960),
        (2, 40960),
        (3, 40960),
        (4, 40960),
        (5, 40960),
        (17, 48),
        (19, 52),      # non-16B-aligned nbytes (4B aligned)
        (23, 65536),   # CTA-per-item path (>=65536)
        (25, 70000),   # CTA-per-item + tail
        (1023, 1024),
        (1025, 16384),
    ]
    rng = np.random.default_rng(123)
    for variant in [v for v, ok in [("sharded_p2p", has_p2p), ("sharded_nvls", has_nvls)] if ok]:
        target_bufs = vmm_bufs if variant == "sharded_nvls" else dec_bufs
        for idx, (n_items, nb) in enumerate(cases):
            stride = ((nb + 15) // 16) * 16
            max_blks = buf_bytes // stride
            s_blk = rng.permutation(max_blks)[:n_items].astype(np.int64)
            d_blk = rng.permutation(max_blks)[:n_items].astype(np.int64)
            s_off = s_blk * stride
            d_off = d_blk * stride
            for i, d in enumerate(decode_devs):
                with torch.cuda.device(d):
                    target_bufs[i].zero_()
                    done_tensors[i].zero_()
                torch.cuda.synchronize(d)
            d_s = [torch.from_numpy(s_off).to(f"cuda:{d}") for d in decode_devs]
            d_d = [torch.from_numpy(d_off).to(f"cuda:{d}") for d in decode_devs]
            slot = idx % 64
            for i, d in enumerate(decode_devs):
                with torch.cuda.device(d):
                    if variant == "sharded_p2p":
                        ext.ipc_warm_pull_sharded_p2p(
                            prod_ptr, dec_ptrs, d_s[i], d_d[i], nb, i, len(decode_devs), 4, done_ptrs, slot
                        )
                    else:
                        ext.ipc_warm_pull_sharded_nvls(
                            prod_ptr, mc_vas[i], d_s[i], d_d[i], nb, i, len(decode_devs), 4, done_ptrs, slot
                        )
            for d in decode_devs:
                torch.cuda.synchronize(d)
            # Check done count == 4 on all ranks
            for i in range(len(decode_devs)):
                val = int(done_tensors[i][slot].item())
                assert val == len(decode_devs), f"{variant} case {(n_items, nb)} rank {i} done={val}"
            # Check every single item byte-for-byte on all 4 GPUs
            for k in range(n_items):
                so = int(s_off[k])
                do = int(d_off[k])
                ref_bytes = prod_buf[so : so + nb].cpu()
                for i in range(len(decode_devs)):
                    got_bytes = target_bufs[i][do : do + nb].cpu()
                    assert torch.equal(got_bytes, ref_bytes), (
                        f"MISMATCH {variant} case={(n_items, nb)} item={k} rank={i}"
                    )
        print(f"  [PASS] {variant}: all {len(cases)} edge cases 0-bit error!")

    for oid in reversed(mc_obj_ids):
        ext.nvls_release_multicast(oid)


def run_cpu_offset_bench(ext: Any) -> None:
    print("\n" + "=" * 72)
    print("CPU OFFSET-TABLE BUILD MICROBENCH (35 layers x 33,000 blocks)")
    print("=" * 72)
    rng = np.random.default_rng(7)
    n_layers = 35
    n_blocks = 33000  # ~530K tokens / 16 tokens-per-block
    # Simulate 88% Indexer K (1 bundle of 33K) + 12% MLA (35 layers x ~4K blocks, some equal, some per-layer)
    n_partial = 4000
    s_lists = [rng.integers(0, 120000, size=n_partial, dtype=np.int64).tolist() for _ in range(n_layers)]
    d_lists = [rng.integers(0, 120000, size=n_partial, dtype=np.int64).tolist() for _ in range(n_layers)]
    # Make 60% of positions equal across layers (common in partial_csa)
    for l in range(1, n_layers):
        s_lists[l][:2400] = s_lists[0][:2400]
        d_lists[l][:2400] = d_lists[0][:2400]
    r_offs = [l * 8192 for l in range(n_layers)]
    l_offs = [l * 8192 for l in range(n_layers)]
    r_stride = 367360
    l_stride = 367360

    # NumPy baseline (mirrors pull_worker.py L1642-1688)
    times_np = []
    for _ in range(10):
        t0 = time.perf_counter()
        s_mat = np.asarray(s_lists, dtype=np.int64)
        d_mat = np.asarray(d_lists, dtype=np.int64)
        eq_mask = (s_mat == s_mat[0]).all(axis=0) & (d_mat == d_mat[0]).all(axis=0)
        s_eq = s_mat[0, eq_mask] * r_stride + 0
        d_eq = d_mat[0, eq_mask] * l_stride + 0
        fb_mask = ~eq_mask
        s_fb = (s_mat[:, fb_mask] * r_stride + np.asarray(r_offs, dtype=np.int64)[:, None]).reshape(-1)
        d_fb = (d_mat[:, fb_mask] * l_stride + np.asarray(l_offs, dtype=np.int64)[:, None]).reshape(-1)
        times_np.append((time.perf_counter() - t0) * 1e3)
    print(
        f"[cpu-bench] NumPy partial_csa (35L x 4K): median={np.median(times_np):.2f} ms "
        f"(eq={s_eq.size}, fb={s_fb.size})"
    )

    if hasattr(ext, "build_partial_csa_offsets"):
        h_s_eq = torch.empty(n_partial, dtype=torch.int64, pin_memory=True)
        h_d_eq = torch.empty(n_partial, dtype=torch.int64, pin_memory=True)
        h_s_fb = torch.empty(n_layers * n_partial, dtype=torch.int64, pin_memory=True)
        h_d_fb = torch.empty(n_layers * n_partial, dtype=torch.int64, pin_memory=True)
        times_cpp = []
        for _ in range(10):
            t0 = time.perf_counter()
            n_eq, n_fb = ext.build_partial_csa_offsets(
                s_lists, d_lists, r_stride, l_stride, 0, 0, r_offs, l_offs,
                126131, 126131, h_s_eq, h_d_eq, h_s_fb, h_d_fb
            )
            times_cpp.append((time.perf_counter() - t0) * 1e3)
        assert n_eq == int(s_eq.size) and n_fb == int(s_fb.size)
        assert np.array_equal(h_s_eq[:n_eq].numpy(), s_eq)
        assert np.array_equal(h_d_eq[:n_eq].numpy(), d_eq)
        assert np.array_equal(h_s_fb[:n_fb].numpy(), s_fb)
        assert np.array_equal(h_d_fb[:n_fb].numpy(), d_fb)
        print(
            f"[cpu-bench] C++   partial_csa (35L x 4K): median={np.median(times_cpp):.2f} ms "
            f"(speedup={np.median(times_np)/np.median(times_cpp):.1f}x, BITWISE=PASS)"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate20", action="store_true", help="Run Gate 2.0 probe")
    parser.add_argument("--bench", action="store_true", help="Run GPU microbenchmark")
    parser.add_argument("--edge", action="store_true", help="Run edge-case bitwise tests")
    parser.add_argument("--cpu", action="store_true", help="Run CPU offset-table bench")
    parser.add_argument("--prod-dev", type=int, default=0)
    parser.add_argument("--decode-devs", type=str, default="4,5,6,7")
    parser.add_argument("--kv-bytes", type=int, default=46335484160)
    parser.add_argument("--num-items", type=int, default=76000)
    parser.add_argument("--nbytes", type=int, default=40960)
    parser.add_argument("--ctas", type=str, default="4,8")
    parser.add_argument(
        "--variants",
        type=str,
        default="baseline,l2bypass,sharded_p2p,sharded_nvls",
    )
    args = parser.parse_args()

    decode_devs = [int(x) for x in args.decode_devs.split(",") if x.strip()]
    ctas_list = [int(x) for x in args.ctas.split(",") if x.strip()]
    variants = [x.strip() for x in args.variants.split(",") if x.strip()]

    ext = load_ext()
    enable_all_p2p([args.prod_dev] + decode_devs)

    if args.gate20:
        run_gate20(ext, decode_devs, args.kv_bytes)
    if args.cpu:
        run_cpu_offset_bench(ext)
    if args.edge:
        run_edge_case_tests(ext, args.prod_dev, decode_devs)
    if args.bench:
        run_microbench(
            ext,
            args.prod_dev,
            decode_devs,
            args.num_items,
            args.nbytes,
            ctas_list,
            variants,
        )


if __name__ == "__main__":
    main()
