# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral Large 4 platform entry point.

The implementation lives under `nvidia/`; this module re-exports the model
class used by the model registry. DSpark speculative decoding and the ROCm
implementation are not ported to this tree.
"""

from typing import TYPE_CHECKING

from vllm.platforms import current_platform

__all__ = ["MistralLarge4DSparkForCausalLM", "MistralLarge4ForCausalLM"]

if TYPE_CHECKING:
    from .nvidia.dspark import MistralLarge4DSparkForCausalLM
    from .nvidia.model import MistralLarge4ForCausalLM
elif current_platform.is_cuda():
    from .nvidia.dspark import MistralLarge4DSparkForCausalLM  # noqa: E402
    from .nvidia.model import MistralLarge4ForCausalLM  # noqa: E402
else:
    raise NotImplementedError("Mistral Large 4 is only supported on NVIDIA GPUs.")
