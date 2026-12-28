# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Swap-AB FP8 block-scaled GEMM for small M on SM90.

DeepGEMM's SM90 kernels put tokens on the WGMMA M side (64-row granularity),
so their cost steps up at M = 65, 129, 193. The TensorRT-LLM DeepGEMM fork
shipped in FlashInfer has a swap-AB kernel (weight rows on M, tokens on N in
steps of 8) but selects it only for M < 32. This module builds a copy of that
GEMM whose dispatch always takes the swap-AB path, and uses it for the
(N, K, M) listed in the JSON file named by VLLM_FP8_SWAPAB_TABLE:

    {"shapes": {"N,K": [[m_lo, m_hi], ...]}}

with M rounded up to a multiple of 4 before the lookup (both kernels change
tiles only at multiples of 8 or 64). Results are bit-identical to DeepGEMM
for the same FP8 inputs and scales.
"""

import functools
import json
import os
from pathlib import Path

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_TABLE_ENV = "VLLM_FP8_SWAPAB_TABLE"
_MODULE_NAME = "fp8_blockscale_gemm_90_vllm_swapab"
_SRC_SUBDIR = "nv_internal/tensorrt_llm/kernels/cutlass_kernels/fp8_blockscale_gemm"
_DISPATCH_ORIG = """  uint32_t m_threshold = 32;
  if (shape_m >= m_threshold) {"""
_DISPATCH_SWAPAB = """  uint32_t m_threshold = 32;
  if (false) {"""


@functools.cache
def _table() -> dict[tuple[int, int], tuple[tuple[int, int], ...]]:
    path = os.environ.get(_TABLE_ENV, "")
    if not path:
        return {}
    with open(path) as f:
        shapes = json.load(f)["shapes"]
    table = {
        tuple(int(v) for v in key.split(",")): tuple(
            (int(lo), int(hi)) for lo, hi in ranges
        )
        for key, ranges in shapes.items()
    }
    logger.info("FP8 swap-AB GEMM enabled for %d (N, K) shapes from %s",
                len(table), path)
    return table


def use_swapab(m: int, n: int, k: int) -> bool:
    ranges = _table().get((n, k))
    if not ranges or m == 0:
        return False
    m4 = (m + 3) // 4 * 4
    return any(lo <= m4 <= hi for lo, hi in ranges)


def _mirror_sources(dst: Path) -> Path:
    """Copy the upstream GEMM sources with the dispatch forced to swap-AB.
    Files are rewritten only when their content differs, so concurrent
    workers and later runs reuse the cached build."""
    from flashinfer.jit import env as jit_env

    src = jit_env.FLASHINFER_CSRC_DIR / _SRC_SUBDIR
    out = dst / "fp8_blockscale_gemm"
    for path in src.rglob("*"):
        if not path.is_file():
            continue
        data = path.read_bytes()
        if path.name == "fp8_blockscale_gemm_kernel.cuh":
            text = data.decode()
            assert text.count(_DISPATCH_ORIG) == 1, "unexpected FlashInfer source"
            data = text.replace(_DISPATCH_ORIG, _DISPATCH_SWAPAB).encode()
        target = out / path.relative_to(src)
        if target.exists() and target.read_bytes() == data:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
        tmp.write_bytes(data)
        tmp.replace(target)
    return out / "fp8_blockscale_gemm.cu"


@functools.cache
def _runner(device: torch.device):
    from flashinfer.jit import env as jit_env
    from flashinfer.jit.core import gen_jit_spec, sm90a_nvcc_flags

    csrc = jit_env.FLASHINFER_CSRC_DIR
    nv = csrc / "nv_internal"
    src_dir = Path(
        os.environ.get(
            "VLLM_FP8_SWAPAB_SRC_DIR", Path.home() / ".cache" / "vllm_fp8_swapab"
        )
    )
    spec = gen_jit_spec(
        _MODULE_NAME,
        [
            _mirror_sources(src_dir),
            csrc / "fp8_blockscale_gemm_sm90_binding.cu",
            csrc / "fused_moe/cutlass_backend/deepgemm_jit_setup.cu",
            nv / "cpp/common/envUtils.cpp",
            nv / "cpp/common/logger.cpp",
            nv / "cpp/common/stringUtils.cpp",
            nv / "cpp/common/tllmException.cpp",
            nv / "cpp/common/memoryUtils.cu",
        ],
        extra_cuda_cflags=sm90a_nvcc_flags
        + [
            "-DCOMPILE_HOPPER_TMA_GEMMS",
            "-DENABLE_BF16",
            "-DENABLE_FP8",
            "-DENABLE_FP8_BLOCK_SCALE",
            "-DCUTLASS_ENABLE_GDC_FOR_SM90=1",
        ],
        extra_ldflags=["-lnvrtc", "-lcuda"],
        extra_include_paths=[
            nv,
            nv / "include",
            nv / "tensorrt_llm/cutlass_extensions/include",
            nv / "tensorrt_llm/kernels/cutlass_kernels/include",
            nv / "tensorrt_llm/kernels/cutlass_kernels",
        ],
    )
    module = spec.build_and_load()
    module.set_deepgemm_jit_include_dirs([str(nv / "tensorrt_llm")])
    runner = module.init()
    # The W8A8 path never touches the workspace, but the binding requires one.
    workspace = torch.empty(256, dtype=torch.uint8, device=device)
    runner.configure_workspace(workspace)
    return runner, workspace


def swapab_fp8_gemm_nt(
    q_input: torch.Tensor,
    input_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    output: torch.Tensor,
) -> bool:
    """Run the GEMM with swap-AB if the operand layouts allow it.

    Args:
        q_input: (M, K) FP8 activations.
        input_scale: (M, K/128) fp32 scales, MN-major with M padded to 4.
        weight: (N, K) FP8 weight.
        weight_scale: (ceil(N/128), K/128) fp32 block scales.
        output: (M, N) bf16 output.

    Returns:
        False (nothing launched) if a layout is unsupported.
    """
    m, k = q_input.shape
    n = weight.shape[0]
    if not (
        input_scale.dtype == torch.float32
        and weight_scale.dtype == torch.float32
        and input_scale.stride() == (1, (m + 3) // 4 * 4)
        and weight_scale.shape == ((n + 127) // 128, k // 128)
        and weight_scale.is_contiguous()
        and q_input.is_contiguous()
        and weight.is_contiguous()
        and output.is_contiguous()
        and n % 64 == 0
        and k % 128 == 0
    ):
        return False
    runner, _ = _runner(q_input.device)
    runner.run_gemm(q_input, weight, output, input_scale, weight_scale)
    return True
