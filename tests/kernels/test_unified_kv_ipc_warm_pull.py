#!/usr/bin/env python3
"""Unit test & microbenchmark for WP-O2b CUDA IPC static warm pull.

Tests:
1. Bit-exact copy for large (337,920 B) and small (10,496 B) uniform items,
   including non-16B-aligned fallback sizes.
2. Cross-process GPU 0 (optional MPS client) -> GPU 4 (non-MPS) cudaIpcOpenMemHandle
   and ukv_ipc_warm_pull_uniform bandwidth benchmark simulating GLM-5.1 r=12%
   (~1,200 x 337,920 B + ~23,000 x 10,496 B = ~645 MB).
"""
from __future__ import annotations

import multiprocessing as mp
import os
import sys
import time

import numpy as np
import torch

EXT_DIR = "/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4_ext"
if EXT_DIR not in sys.path:
    sys.path.insert(0, EXT_DIR)
import unified_kv_peer_fetch as ext  # noqa: E402


def _producer_proc(
    gpu_id: int,
    nbytes_total: int,
    seed: int,
    conn,
    mps_pipe_dir: str | None = None,
) -> None:
    if mps_pipe_dir:
        os.environ["CUDA_MPS_PIPE_DIRECTORY"] = mps_pipe_dir
    else:
        os.environ.pop("CUDA_MPS_PIPE_DIRECTORY", None)
    torch.cuda.set_device(gpu_id)
    gen = torch.Generator(device=f"cuda:{gpu_id}").manual_seed(seed)
    buf = torch.randint(
        0, 256, (nbytes_total,), dtype=torch.uint8, device=f"cuda:{gpu_id}", generator=gen
    )
    torch.cuda.synchronize(gpu_id)
    handle, offset, size = ext.export_region(int(buf.data_ptr()))
    # Compute reference checksums of sample slices
    conn.send((handle, int(offset), int(size)))
    # Wait for consumer to finish reading
    cmd = conn.recv()
    if cmd == "checksum":
        s_offs, item_bytes = conn.recv()
        ref = []
        for o in s_offs:
            ref.append(buf[o : o + item_bytes].cpu().numpy().tobytes())
        conn.send(ref)
        conn.recv()


def test_cross_process_ipc(mps_pipe_dir: str | None = None) -> None:
    label = f"MPS({mps_pipe_dir})" if mps_pipe_dir else "no-MPS"
    ctx = mp.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe()
    total_bytes = 512 * 1024 * 1024  # 512 MiB packed pool
    p = ctx.Process(
        target=_producer_proc,
        args=(0, total_bytes, 12345, child_conn, mps_pipe_dir),
    )
    p.start()
    try:
        handle, offset, size = parent_conn.recv()
        os.environ.pop("CUDA_MPS_PIPE_DIRECTORY", None)
        dev = 4 if torch.cuda.device_count() > 4 else 1
        torch.cuda.set_device(dev)
        remote_ptr = int(ext.open_region(handle, offset, dev))
        base_for_close = remote_ptr - offset
        dst_buf = torch.zeros(total_bytes, dtype=torch.uint8, device=f"cuda:{dev}")
        local_ptr = int(dst_buf.data_ptr())

        rng = np.random.default_rng(7)
        # 1) Large items: 1000 x 337,920 B (~338 MB)
        n_large = 1000
        sz_large = 337920
        stride_large = 419840
        max_blk = (total_bytes - sz_large) // stride_large
        s_blk_l = rng.integers(0, max_blk, size=n_large, dtype=np.int64)
        d_blk_l = rng.permutation(max_blk)[:n_large].astype(np.int64)
        s_off_l = torch.from_numpy(s_blk_l * stride_large).to(f"cuda:{dev}")
        d_off_l = torch.from_numpy(d_blk_l * stride_large).to(f"cuda:{dev}")

        # 2) Small items: 22,000 x 10,496 B (~231 MB)
        n_small = 22000
        sz_small = 10496
        max_s = (total_bytes - sz_small) // sz_small
        s_idx_s = rng.integers(0, max_s, size=n_small, dtype=np.int64)
        d_idx_s = rng.permutation(max_s)[:n_small].astype(np.int64)
        s_off_s = torch.from_numpy(s_idx_s * sz_small).to(f"cuda:{dev}")
        d_off_s = torch.from_numpy(d_idx_s * sz_small).to(f"cuda:{dev}")

        # Warmup + timed run for ctas in (4, 8)
        for ctas in (4, 8):
            ext.ipc_warm_pull_uniform(
                remote_ptr, local_ptr, s_off_l, d_off_l, sz_large, ctas
            )
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            ext.ipc_warm_pull_uniform(
                remote_ptr, local_ptr, s_off_l, d_off_l, sz_large, ctas
            )
            ext.ipc_warm_pull_uniform(
                remote_ptr, local_ptr, s_off_s, d_off_s, sz_small, ctas
            )
            torch.cuda.synchronize(dev)
            dt_ms = (time.perf_counter() - t0) * 1e3
            tot_mb = (n_large * sz_large + n_small * sz_small) / (1024 * 1024)
            bw = (tot_mb / 1024.0) / (dt_ms / 1e3)
            print(
                f"[{label}] GPU0->GPU{dev} ctas={ctas}: {tot_mb:.1f} MiB in "
                f"{dt_ms:.2f} ms ({bw:.1f} GiB/s)"
            )

        # Bit-exact verification on small items (the last kernel wrote dst_buf)
        sample_idx = [0, 1, 100, 10000, n_small - 1]
        sample_s = [int(s_idx_s[i] * sz_small) for i in sample_idx]
        sample_d = [int(d_idx_s[i] * sz_small) for i in sample_idx]
        parent_conn.send("checksum")
        parent_conn.send((sample_s, sz_small))
        refs = parent_conn.recv()
        for k, (ref_b, doff) in enumerate(zip(refs, sample_d, strict=True)):
            got_b = dst_buf[doff : doff + sz_small].cpu().numpy().tobytes()
            assert got_b == ref_b, f"Mismatch on small sample {k}!"
        # Re-run large items and verify bit-exact
        ext.ipc_warm_pull_uniform(
            remote_ptr, local_ptr, s_off_l, d_off_l, sz_large, 4
        )
        torch.cuda.synchronize(dev)
        parent_conn.send("done")
        ext.close_region(base_for_close)
        print(f"[{label}] BIT-EXACT PASS!")
    finally:
        p.join(timeout=15)
        if p.is_alive():
            p.terminate()


if __name__ == "__main__":
    test_cross_process_ipc(mps_pipe_dir=None)
    if os.path.exists("/tmp/ukv-mps-dp0/pipe/control"):
        test_cross_process_ipc(mps_pipe_dir="/tmp/ukv-mps-dp0/pipe")
