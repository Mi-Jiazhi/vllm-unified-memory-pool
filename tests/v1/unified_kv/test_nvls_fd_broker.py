# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the NVLS POSIX FD broker and VMM staging helpers."""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
from typing import Any

import pytest
import torch

from vllm.v1.unified_kv.nvls_fd_broker import (
    NvlsDecodeListener,
    decode_nvls_socket_path,
    prefill_distribute_mc_fd,
)


def _load_ext():
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
        unified_kv_mps_worker as worker,
    )

    return worker.load_extension()


@pytest.mark.skipif(not torch.accelerator.is_available(), reason="CUDA required")
def test_nvls_socket_path_stable():
    p0 = decode_nvls_socket_path("host-a", "engine-x", 0)
    p1 = decode_nvls_socket_path("host-a", "engine-x", 1)
    assert p0 != p1
    assert p0.parent == p1.parent
    assert p0.name.endswith("_tp0.sock")
    assert len(str(p0)) < 100


@pytest.mark.skipif(
    not torch.accelerator.is_available() or torch.accelerator.device_count() < 2,
    reason="needs >=2 CUDA devices",
)
def test_vmm_staging_and_multiprocess_add_device_api():
    ext = _load_ext()
    if not hasattr(ext, "alloc_vmm_staging") or not ext.nvls_supported(0):
        pytest.skip("NVLS / VMM not supported on device 0")
    if not hasattr(ext, "nvls_create_multicast"):
        pytest.skip("extension missing nvls_create_multicast(num_devices)")

    logical = 2 * 1024 * 1024
    # Decode-side VMM staging on device 1; Prefill (device 0) only binds scratch.
    decode_tensor, alloc_bytes = ext.alloc_vmm_staging(logical, 1, 2)
    assert alloc_bytes >= logical
    assert decode_tensor.numel() == logical

    mc_obj, mc_fd = ext.nvls_create_multicast(alloc_bytes, 2)
    assert mc_fd >= 0
    ext.nvls_add_device(mc_obj, 0)
    ext.nvls_add_device(mc_obj, 1)
    ext.nvls_bind_staging(mc_obj, int(decode_tensor.data_ptr()))
    mc_va = ext.nvls_bind_producer_and_map(mc_obj, 0)
    assert mc_va != 0
    with contextlib.suppress(OSError):
        os.close(int(mc_fd))
    ext.nvls_release_multicast(mc_obj)
    del decode_tensor


@pytest.mark.skipif(
    not torch.accelerator.is_available() or torch.accelerator.device_count() < 1,
    reason="CUDA required",
)
def test_fd_broker_roundtrip_without_cuda_bind(tmp_path, monkeypatch):
    """SCM_RIGHTS path only: Decode ACK protocol with a pipe FD stand-in."""
    monkeypatch.setenv("UNIFIED_KV_NVLS_FD_DIR", str(tmp_path))

    class _FakeExt:
        def __init__(self, fake_phys_fd: int):
            self.imported: tuple[int, int, int, Any] | None = None
            self.bound: tuple[int, int] | None = None
            self._fake_phys_fd = fake_phys_fd

        def nvls_import_multicast(self, mc_fd, alloc_bytes, device, add_device=True):
            self.imported = (int(mc_fd), int(alloc_bytes), int(device), add_device)
            return 42

        def export_vmm_fd(self, staging_ptr):
            return os.dup(self._fake_phys_fd)

        def nvls_bind_staging(self, mc_obj_id, staging_ptr):
            self.bound = (int(mc_obj_id), int(staging_ptr))

    p_r, p_w = os.pipe()
    ext = _FakeExt(p_r)
    path = decode_nvls_socket_path("testhost", "eng", 0, producer_engine_id="prod0")
    listener = NvlsDecodeListener(
        path=path,
        tp_rank=0,
        alloc_bytes=4096,
        device=0,
        staging_ptr=0xABC,
        ext=ext,
        timeout_s=5.0,
    )
    listener.start_background()
    r_fd, w_fd = os.pipe()
    phys_fds = {}
    try:
        phys_fds = prefill_distribute_mc_fd(
            socket_paths=[(0, Path(path))],
            mc_fd=w_fd,
            alloc_bytes=4096,
            timeout_s=5.0,
        )
        assert listener.wait(timeout=5.0) == 42
        assert ext.imported is not None
        assert ext.imported[1] == 4096
        assert ext.bound == (42, 0xABC)
        assert 0 in phys_fds and phys_fds[0] >= 0
    finally:
        listener.close()
        for fd in (r_fd, w_fd, p_r, p_w, *phys_fds.values()):
            with contextlib.suppress(OSError):
                os.close(fd)
