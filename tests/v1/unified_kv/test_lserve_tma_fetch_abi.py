# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""ABI guard tests for the lserve_tma_fetch extension.

The extension is loaded from a pre-built ``.so``, so source and binary can drift
apart silently. ``_validate_extension_abi`` exists to turn that into a load-time
error instead of an ``AttributeError`` raised deep inside a decode layer, and
these tests pin the symbols it must require.
"""

import types

import pytest

from vllm.v1.attention.backends.lserve_tma_fetch import _validate_extension_abi

_MIN_REQUEST_BUFFER_BYTES = (4 + 257 + 4096 + 4096 + 256 + 256) * 4

# Symbols a current build must expose. The last four are the split fire/wait
# entry points added for overlapped fetch (step 10).
_CURRENT_SYMBOLS = (
    "get_request_buffer_bytes",
    "pk_install_request_slot",
    "lru_abi_version",
    "lru_get_block_rows_for_layer_cpu",
    "lru_plan_installs_from_compact_cpu",
    "lru_plan_installs_from_compact_gpu_inputs",
    "lru_commit_installs_cpu",
    "lru_clear_cpu",
    "launch_build_remote_page_table_with_lru_inputs",
    "launch_fire",
    "launch_wait",
    "copy_fetch_status_async",
    "fetch_status_bytes",
)

_SPLIT_FETCH_SYMBOLS = (
    "launch_fire",
    "launch_wait",
    "copy_fetch_status_async",
    "fetch_status_bytes",
)


def _fake_ext(
    symbols=_CURRENT_SYMBOLS,
    *,
    request_buffer_bytes: int = _MIN_REQUEST_BUFFER_BYTES,
    status_bytes: int = 64,
):
    ext = types.SimpleNamespace()
    for name in symbols:
        setattr(ext, name, lambda *a, **k: None)
    # These two are queried for their values, not just their presence.
    ext.get_request_buffer_bytes = lambda: request_buffer_bytes
    ext.fetch_status_bytes = lambda: status_bytes
    return ext


def test_current_build_is_accepted():
    _validate_extension_abi(_fake_ext())


@pytest.mark.parametrize("dropped", _SPLIT_FETCH_SYMBOLS)
def test_missing_split_fetch_symbol_is_rejected(dropped):
    """A pre-step-10 build must fail at load, not mid-layer."""
    symbols = tuple(s for s in _CURRENT_SYMBOLS if s != dropped)
    ext = _fake_ext(symbols)
    if dropped == "fetch_status_bytes":
        # Presence is checked via hasattr, so remove the value shim too.
        del ext.fetch_status_bytes
    with pytest.raises(RuntimeError, match="ABI is outdated"):
        _validate_extension_abi(ext)


def test_missing_legacy_symbol_is_still_rejected():
    """Adding new required symbols must not drop the existing ones."""
    symbols = tuple(s for s in _CURRENT_SYMBOLS if s != "pk_install_request_slot")
    with pytest.raises(RuntimeError, match="pk_install_request_slot"):
        _validate_extension_abi(_fake_ext(symbols))


def test_undersized_request_buffer_is_rejected():
    with pytest.raises(RuntimeError, match="request buffer"):
        _validate_extension_abi(
            _fake_ext(request_buffer_bytes=_MIN_REQUEST_BUFFER_BYTES - 4)
        )


def test_undersized_fetch_status_is_rejected():
    """The overlapped driver decodes four int32 fields from this record."""
    with pytest.raises(RuntimeError, match="FetchStatus is 8 bytes"):
        _validate_extension_abi(_fake_ext(status_bytes=8))


def test_error_messages_name_the_rebuild_command():
    """The failure has to tell the operator how to fix it."""
    with pytest.raises(RuntimeError, match="setup.py install"):
        _validate_extension_abi(_fake_ext(status_bytes=4))
