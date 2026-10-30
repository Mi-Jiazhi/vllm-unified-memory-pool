# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused ops for deepseek_v32 (eager / breakable-cudagraph path).

These recover fusions that vLLM's torch.compile passes would normally do but
that don't fire when running eager under the breakable CUDA graph.
"""

from vllm.model_executor.layers.fused_allreduce_gemma_rms_norm import (
    fused_allreduce_rms_norm,
)

__all__ = ["fused_allreduce_rms_norm"]
