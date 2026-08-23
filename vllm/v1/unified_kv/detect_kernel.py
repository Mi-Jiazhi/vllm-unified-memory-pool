# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Loader for the fused split-detect CUDA extension (csrc/unified_kv_detect).

The extension collapses the whole detect/compact/resolve segment — including
the padded-replay preprocessing the Python path does with torch.cat/clone —
into a single kernel launch over caller-owned workspaces. When it is absent
(e.g. the extension was never built), callers fall back to the Triton path.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
from pathlib import Path

_DETECT_EXT = None
_DETECT_EXT_TRIED = False


def detect_kernel_module():
    """The loaded fused detect module, or None when unavailable."""
    global _DETECT_EXT, _DETECT_EXT_TRIED
    if _DETECT_EXT_TRIED:
        return _DETECT_EXT
    _DETECT_EXT_TRIED = True
    if os.environ.get("UNIFIED_KV_DETECT_CPP", "1") == "0":
        return None
    for name in ("vllm._unified_kv_detect", "unified_kv_detect"):
        try:
            _DETECT_EXT = importlib.import_module(name)
            return _DETECT_EXT
        except ImportError:
            continue
    # In-place build inside the source tree (csrc/unified_kv_detect).
    repo_root = Path(__file__).resolve().parents[3]
    for so_path in sorted(
        (repo_root / "csrc" / "unified_kv_detect").glob("unified_kv_detect*.so")
    ):
        try:
            spec = importlib.util.spec_from_file_location(
                "unified_kv_detect", so_path
            )
            if spec is None or spec.loader is None:
                continue
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            _DETECT_EXT = module
            return _DETECT_EXT
        except (ImportError, OSError):
            continue
    return None
