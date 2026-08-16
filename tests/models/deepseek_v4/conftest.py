# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.v1.unified_kv.config import reset_unified_kv_config_cache


@pytest.fixture(autouse=True)
def _fresh_unified_kv_config_cache():
    # The production config parse is cached process-wide; tests mutate
    # os.environ and must not leak cached configs into each other.
    reset_unified_kv_config_cache()
    yield
    reset_unified_kv_config_cache()
