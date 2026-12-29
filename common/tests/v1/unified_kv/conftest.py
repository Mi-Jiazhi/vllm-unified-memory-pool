# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os

import pytest

from vllm.v1.unified_kv.config import reset_unified_kv_config_cache

# The C++ ledger's per-request plan checks (validate_plan) are OFF by default
# because they cost ~1.8 ms per call on the decode hot path and are redundant
# with these tests. Turn them back on here: the tests below assert their exact
# error messages, and the switch is read once per process by the extension, so
# it has to be set before any test runs.
os.environ.setdefault("UNIFIED_KV_VALIDATE_PLAN", "1")


@pytest.fixture(autouse=True)
def _fresh_unified_kv_config_cache():
    # The production config parse is cached process-wide; tests mutate
    # os.environ and must not leak cached configs into each other.
    reset_unified_kv_config_cache()
    yield
    reset_unified_kv_config_cache()
