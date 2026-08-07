# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental SM carveout helpers for torch.compile.

This is intentionally env-gated and scoped to compilation/warmup paths.  It is
used by LServe Unified KV experiments where a prefill-side persistent kernel
reserves a few SMs and Inductor should compile persistent matmul templates with
the reduced effective SM count.
"""

from __future__ import annotations

import os
from collections.abc import Generator
from contextlib import ExitStack, contextmanager

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int = 0) -> int:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    try:
        return int(value)
    except ValueError:
        logger.warning("Ignoring invalid integer env %s=%r", name, value)
        return default


@contextmanager
def _torch_sm_carveout(carveout: int) -> Generator[None, None, None]:
    if carveout <= 0:
        yield
        return
    setter = getattr(torch._C, "_set_sm_carveout_experimental", None)
    if setter is None:
        logger.warning_once(
            "LSERVE_TORCH_COMPILE_SM_CARVEOUT=%d requested, but "
            "torch._C._set_sm_carveout_experimental is unavailable.",
            carveout,
        )
        yield
        return
    logger.info_once(
        "Applying experimental torch SM carveout during compilation: %d SMs",
        carveout,
    )
    setter(carveout)
    try:
        yield
    finally:
        setter(None)


def _env_str(name: str, default: str = "") -> str:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower()


def _compile_gemm_mode() -> str:
    mode = _env_str("LSERVE_TORCH_COMPILE_GEMM_MODE", "")
    if not mode and _env_bool("LSERVE_TORCH_COMPILE_FORCE_TRITON_TMA", False):
        # Backward-compatible alias used by earlier experiments.
        mode = "tma"
    if mode in ("", "none", "default", "off", "0", "false"):
        return ""
    if mode not in ("tma", "native"):
        logger.warning(
            "Ignoring invalid LSERVE_TORCH_COMPILE_GEMM_MODE=%r; "
            "expected one of: tma, native",
            mode,
        )
        return ""
    return mode


@contextmanager
def _inductor_triton_gemm_config(mode: str) -> Generator[None, None, None]:
    if not mode:
        yield
        return
    try:
        from torch._inductor import config as inductor_config
    except Exception:
        logger.warning("Unable to import torch._inductor.config", exc_info=True)
        yield
        return

    if mode == "tma":
        patches = {
            "max_autotune": True,
            "triton.enable_persistent_tma_matmul": True,
            "triton.native_matmul": False,
            "max_autotune_gemm_backends": "TRITON",
            "test_configs.autotune_choice_name_regex": "tma",
        }
        logger.info_once(
            "Forcing Inductor Triton persistent TMA matmul choices for "
            "experimental SM carveout."
        )
    else:
        patches = {
            "max_autotune": True,
            "triton.enable_persistent_tma_matmul": False,
            "triton.native_matmul": True,
            "max_autotune_gemm_backends": "TRITON",
        }
        logger.info_once(
            "Forcing Inductor native Triton matmul choices for "
            "experimental SM carveout."
        )

    with inductor_config.patch(patches):
        yield


@contextmanager
def lserve_torch_compile_sm_carveout_context() -> Generator[None, None, None]:
    """Apply experimental LServe torch.compile SM carveout settings.

    Environment variables:
    - ``LSERVE_TORCH_COMPILE_SM_CARVEOUT``: positive integer SMs to reserve.
    - ``LSERVE_TORCH_COMPILE_GEMM_MODE``: optional GEMM policy:
      ``tma`` forces persistent TMA matmul; ``native`` forces native Triton
      matmul; unset leaves the default Inductor policy.
    - ``LSERVE_TORCH_COMPILE_FORCE_TRITON_TMA``: when true, force Inductor's
      Triton persistent TMA matmul path similarly to PyTorch's carveout test.
      This is kept as a backward-compatible alias for
      ``LSERVE_TORCH_COMPILE_GEMM_MODE=tma``.
    """
    carveout = _env_int("LSERVE_TORCH_COMPILE_SM_CARVEOUT", 0)
    gemm_mode = _compile_gemm_mode()
    if carveout <= 0 and not gemm_mode:
        yield
        return
    with ExitStack() as stack:
        stack.enter_context(_torch_sm_carveout(carveout))
        stack.enter_context(_inductor_triton_gemm_config(gemm_mode))
        yield
