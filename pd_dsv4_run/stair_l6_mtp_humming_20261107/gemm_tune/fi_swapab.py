"""FlashInfer's SM90 FP8 block-scale GEMM (TensorRT-LLM's DeepGEMM fork), built
as a separate JIT module whose swap-AB M range is configurable.

Upstream picks the swap-AB kernel (weight rows on the WGMMA M side, tokens on
the N side) only for M < 32. This copy also uses it for
FI_FP8_BS_SWAPAB_LO <= M <= FI_FP8_BS_SWAPAB_HI (read once per process).
"""

import functools
from pathlib import Path

import torch
from flashinfer.jit import env as jit_env
from flashinfer.jit.core import gen_jit_spec, sm90a_nvcc_flags
from flashinfer.jit.cpp_ext import is_cuda_version_at_least

NAME = 'fp8_blockscale_gemm_90_swapab'
SRC_SUBDIR = 'nv_internal/tensorrt_llm/kernels/cutlass_kernels/fp8_blockscale_gemm'
ORIG = """  uint32_t m_threshold = 32;
  if (shape_m >= m_threshold) {"""
PATCHED = """  uint32_t m_threshold = 32;
  static int const swapab_lo = [] {
    char const* e = std::getenv("FI_FP8_BS_SWAPAB_LO");
    return e ? std::atoi(e) : 1;
  }();
  static int const swapab_hi = [] {
    char const* e = std::getenv("FI_FP8_BS_SWAPAB_HI");
    return e ? std::atoi(e) : 0;
  }();
  bool const use_swap_ab = shape_m < m_threshold ||
                           (static_cast<int>(shape_m) >= swapab_lo &&
                            static_cast<int>(shape_m) <= swapab_hi);
  if (!use_swap_ab) {"""


def _prepare_sources(dst: Path) -> Path:
    """Mirror the upstream sources with the dispatch patch, rewriting only
    files whose content changed so ninja does not rebuild every process."""
    src = jit_env.FLASHINFER_CSRC_DIR / SRC_SUBDIR
    out = dst / 'fp8_blockscale_gemm'
    for path in src.rglob('*'):
        if not path.is_file():
            continue
        data = path.read_bytes()
        if path.name == 'fp8_blockscale_gemm_kernel.cuh':
            text = data.decode()
            assert text.count(ORIG) == 1, 'unexpected gemm_dispatch source'
            data = text.replace(ORIG, PATCHED).replace(
                '#include <cstdint>', '#include <cstdint>\n#include <cstdlib>', 1).encode()
        target = out / path.relative_to(src)
        if target.exists() and target.read_bytes() == data:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + '.tmp')
        tmp.write_bytes(data)
        tmp.replace(target)
    return out / 'fp8_blockscale_gemm.cu'


@functools.cache
def get_runner():
    csrc = jit_env.FLASHINFER_CSRC_DIR
    gemm_cu = _prepare_sources(Path(__file__).resolve().parent / 'fi_swapab_src')
    nvcc_flags = sm90a_nvcc_flags + [
        '-DCOMPILE_HOPPER_TMA_GEMMS',
        '-DENABLE_BF16',
        '-DENABLE_FP8',
        *(('-DENABLE_FP8_BLOCK_SCALE',) if is_cuda_version_at_least('12.8') else ()),
        '-DCUTLASS_ENABLE_GDC_FOR_SM90=1',
    ]
    nv = csrc / 'nv_internal'
    spec = gen_jit_spec(
        NAME,
        [
            gemm_cu,
            csrc / 'fp8_blockscale_gemm_sm90_binding.cu',
            csrc / 'fused_moe/cutlass_backend/deepgemm_jit_setup.cu',
            nv / 'cpp/common/envUtils.cpp',
            nv / 'cpp/common/logger.cpp',
            nv / 'cpp/common/stringUtils.cpp',
            nv / 'cpp/common/tllmException.cpp',
            nv / 'cpp/common/memoryUtils.cu',
        ],
        extra_cuda_cflags=nvcc_flags,
        extra_ldflags=['-lnvrtc', '-lcuda'],
        extra_include_paths=[
            nv,
            nv / 'include',
            nv / 'tensorrt_llm/cutlass_extensions/include',
            nv / 'tensorrt_llm/kernels/cutlass_kernels/include',
            nv / 'tensorrt_llm/kernels/cutlass_kernels',
        ],
    )
    module = spec.build_and_load()
    module.set_deepgemm_jit_include_dirs([str(nv / 'tensorrt_llm')])
    return module.init()


class SwapABGemm:
    """W8A8 or BF16-activation GEMM against an FP8 (N, K) weight with
    (N/128, K/128) fp32 block scales. The runner is a per-process singleton
    with one workspace, so it is sized for every (N, K) up front."""

    def __init__(self, max_m: int, shapes, device='cuda'):
        self.runner = get_runner()
        size = max(self.runner.get_workspace_size(max_m, n, k) for n, k in shapes)
        self.workspace = torch.empty(max(size, 1), dtype=torch.uint8, device=device)
        self.runner.configure_workspace(self.workspace)

    def __call__(self, x, w, w_scale, x_scale=None, out=None):
        if out is None:
            out = torch.empty(x.shape[0], w.shape[0], dtype=torch.bfloat16, device=x.device)
        self.runner.run_gemm(x, w, out, x_scale, w_scale)
        return out
