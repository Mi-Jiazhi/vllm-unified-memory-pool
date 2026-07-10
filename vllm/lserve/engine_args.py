# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import TYPE_CHECKING, Any

from vllm.v1.attention.backends.registry import AttentionBackendEnum

if TYPE_CHECKING:
    from vllm.config import ModelConfig
    from vllm.engine.arg_utils import EngineArgs
    from vllm.lserve.attn_config import SpAttnConfig


_LSERVE_ENGINE_ARG_DEFAULTS = {
    "sparse_context_mode": "dense",
    "sparse_decode_mode": "sparse",
    "kv_quant_granularity": "fine_grained",
    "lserve_kv_cache_dtype": "int4",
    "static_sparsity": 0.0,
    # Keep this aligned with EngineArgs.add_cli_args() so non-LServe runs
    # are not misclassified as having LServe features enabled.
    "dynamic_sparse_token_budget": 0,
    "lserve_block_size": 64,
}


def _is_lserve_backend(attention_backend: Any) -> bool:
    lserve_backend = getattr(AttentionBackendEnum, "LSERVE", None)
    if lserve_backend is not None and attention_backend == lserve_backend:
        return True

    backend_name = getattr(attention_backend, "name", None)
    if backend_name == "LSERVE":
        return True

    return isinstance(attention_backend, str) and attention_backend.lower() == "lserve"


def uses_lserve_features(engine_args: "EngineArgs") -> bool:
    if _is_lserve_backend(getattr(engine_args, "attention_backend", None)):
        return True

    if getattr(engine_args, "full_attention_heads_file", None):
        return True

    return any(
        getattr(engine_args, field_name, default_value) != default_value
        for field_name, default_value in _LSERVE_ENGINE_ARG_DEFAULTS.items()
    )


def _validate_full_attention_heads_file(engine_args: "EngineArgs") -> str | None:
    full_attention_heads_file = getattr(engine_args, "full_attention_heads_file", None)
    if not uses_lserve_features(engine_args):
        return full_attention_heads_file

    if not full_attention_heads_file:
        raise ValueError(
            "--full-attention-heads-file is required when LServe features are enabled."
        )

    tsv_path = Path(full_attention_heads_file)
    if not tsv_path.is_file():
        raise ValueError(
            "--full-attention-heads-file must point to an existing TSV file, "
            f"but got: {tsv_path}"
        )

    return str(tsv_path)


def _validate_lserve_kernels(engine_args: "EngineArgs") -> None:
    if not _is_lserve_backend(getattr(engine_args, "attention_backend", None)):
        return

    missing_modules = [
        module_name
        for module_name in ("lserve_kernels.attention", "lserve_kernels.context")
        if importlib.util.find_spec(module_name) is None
    ]
    if missing_modules:
        missing_modules_str = ", ".join(missing_modules)
        raise ValueError(
            "The LServe attention backend requires the LServe kernel modules to "
            f"be installed, but the following modules are missing: {missing_modules_str}."
        )


def create_spattn_config_from_engine_args(
    engine_args: "EngineArgs",
    model_config: "ModelConfig | None" = None,
) -> "SpAttnConfig | None":
    full_attention_heads_file = _validate_full_attention_heads_file(engine_args)
    if not full_attention_heads_file:
        return None

    _validate_lserve_kernels(engine_args)

    if model_config is None:
        model_config = engine_args.create_model_config()

    from vllm.lserve.attn_config import CtxAttnConfig, DecAttnConfig, SpAttnConfig

    hf_config = model_config.hf_config
    num_layers: int = hf_config.num_hidden_layers
    num_kv_heads: int = getattr(
        hf_config, "num_key_value_heads", hf_config.num_attention_heads
    )

    block_size: int = getattr(engine_args, "lserve_block_size", 64)
    sub_chunk: int = max(1, block_size // 4)

    ctx = CtxAttnConfig(
        sparse_context_mode=getattr(engine_args, "sparse_context_mode", "dense"),
    )
    dec = DecAttnConfig(
        sparse_decode_mode=getattr(engine_args, "sparse_decode_mode", "sparse"),
        kv_quant_granularity=getattr(
            engine_args, "kv_quant_granularity", "fine_grained"
        ),
        kv_dtype=getattr(engine_args, "lserve_kv_cache_dtype", "int4"),
        tokens_per_block=block_size,
        sub_chunk_size=sub_chunk,
        dynamic_sparse_token_budget=int(
            getattr(engine_args, "dynamic_sparse_token_budget", 0)
        ),
    )

    return SpAttnConfig.from_tsv(
        full_attention_heads_file,
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        static_sparsity=float(getattr(engine_args, "static_sparsity", 0.0)),
        ctx_attn_config=ctx,
        dec_attn_config=dec,
    )
