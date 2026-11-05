# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""UNIFIED_KV_LATE_RECV_POLL: a store load issued at a step's checkpoint is
collected once more at the end of the step and reports with that step's
output (PLAN_same_step_load_report_20261103 §3.1)."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
)
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.unified_kv.config import (
    drain_before_schedule_enabled,
    get_unified_kv_config,
    late_recv_poll_enabled,
)
from vllm.v1.worker import kv_connector_model_runner_mixin as mixin_module
from vllm.v1.worker.gpu_model_runner import GPUModelRunner
from vllm.v1.worker.kv_connector_model_runner_mixin import (
    KVConnectorModelRunnerMixin,
)

pytestmark = pytest.mark.cpu_test

_BASE_ENV = {"UNIFIED_KV_CONSERVE_POOL": "0"}


@pytest.mark.parametrize(
    "env,late,drain",
    [
        ({"UNIFIED_KV_ROLE": "producer"}, False, False),
        (
            {
                "UNIFIED_KV_ROLE": "producer",
                "UNIFIED_KV_LATE_RECV_POLL": "1",
                "UNIFIED_KV_DRAIN_BEFORE_SCHEDULE": "1",
            },
            True,
            True,
        ),
        (
            {
                "UNIFIED_KV_ROLE": "consumer",
                "UNIFIED_KV_LATE_RECV_POLL": "1",
                "UNIFIED_KV_DRAIN_BEFORE_SCHEDULE": "1",
            },
            False,
            False,
        ),
        (
            {
                "UNIFIED_KV_LATE_RECV_POLL": "1",
                "UNIFIED_KV_DRAIN_BEFORE_SCHEDULE": "1",
            },
            False,
            False,
        ),
    ],
)
def test_switches_apply_to_producer_only(env, late, drain):
    config = get_unified_kv_config({**_BASE_ENV, **env})
    assert late_recv_poll_enabled(config) is late
    assert drain_before_schedule_enabled(config) is drain


def test_empty_step_load_wait_default_and_override():
    assert get_unified_kv_config(_BASE_ENV).empty_step_load_wait_ms == 500
    config = get_unified_kv_config(
        {**_BASE_ENV, "UNIFIED_KV_EMPTY_STEP_LOAD_WAIT_MS": "0"}
    )
    assert config.empty_step_load_wait_ms == 0
    with pytest.raises(ValueError):
        get_unified_kv_config({**_BASE_ENV, "UNIFIED_KV_EMPTY_STEP_LOAD_WAIT_MS": "-1"})


def _base_connector() -> Mock:
    connector = Mock()
    connector.poll_late_recv = lambda wait_s: KVConnectorBase_V1.poll_late_recv(
        connector, wait_s
    )
    return connector


def test_base_connector_polls_nothing():
    assert _base_connector().poll_late_recv(1.0) == (set(), set())


def test_multi_connector_unions_children():
    multi = object.__new__(MultiConnector)
    store = Mock()
    store.poll_late_recv.return_value = ({"a", "b"}, {3})
    other = Mock()
    other.poll_late_recv.return_value = ({"b", "c"}, {4})
    multi._connectors = [store, other, _base_connector()]

    assert multi.poll_late_recv(0.25) == ({"a", "b", "c"}, {3, 4})
    store.poll_late_recv.assert_called_once_with(0.25)
    other.poll_late_recv.assert_called_once_with(0.25)


@pytest.fixture
def connector(monkeypatch):
    connector = Mock()
    connector.poll_late_recv.return_value = ({"late"}, {7})
    monkeypatch.setattr(mixin_module, "has_kv_transfer_group", lambda: True)
    monkeypatch.setattr(mixin_module, "get_kv_transfer_group", lambda: connector)
    return connector


def _set_env(monkeypatch, **env):
    for name, value in {**_BASE_ENV, "UNIFIED_KV_ROLE": "producer", **env}.items():
        monkeypatch.setenv(name, value)


def test_poll_merges_into_step_output(monkeypatch, connector):
    _set_env(monkeypatch, UNIFIED_KV_LATE_RECV_POLL="1")
    output = KVConnectorOutput(finished_recving={"early"}, invalid_block_ids={1})
    invalid_before = output.invalid_block_ids

    merged = KVConnectorModelRunnerMixin.poll_late_kv_recv(output)

    assert merged is output
    assert merged.finished_recving == {"early", "late"}
    assert merged.invalid_block_ids == {1, 7}
    assert invalid_before == {1}
    connector.poll_late_recv.assert_called_once_with(0.0)


def test_poll_creates_output_when_missing(monkeypatch, connector):
    _set_env(monkeypatch, UNIFIED_KV_LATE_RECV_POLL="1")
    output = KVConnectorOutput()

    merged = KVConnectorModelRunnerMixin.poll_late_kv_recv(output)
    assert merged.finished_recving == {"late"}
    assert merged.invalid_block_ids == {7}

    created = KVConnectorModelRunnerMixin.poll_late_kv_recv(None)
    assert created is not None
    assert created.finished_recving == {"late"}


def test_poll_leaves_output_alone_when_nothing_finished(monkeypatch, connector):
    _set_env(monkeypatch, UNIFIED_KV_LATE_RECV_POLL="1")
    connector.poll_late_recv.return_value = (set(), set())
    output = KVConnectorOutput()

    assert KVConnectorModelRunnerMixin.poll_late_kv_recv(output) is output
    assert output.finished_recving is None
    assert KVConnectorModelRunnerMixin.poll_late_kv_recv(None) is None


@pytest.mark.parametrize(
    "env",
    [
        {},
        {"UNIFIED_KV_LATE_RECV_POLL": "1", "UNIFIED_KV_ROLE": "consumer"},
    ],
)
def test_poll_is_off_unless_enabled_on_producer(monkeypatch, connector, env):
    _set_env(monkeypatch, **env)
    output = KVConnectorOutput(finished_recving={"early"})

    assert KVConnectorModelRunnerMixin.poll_late_kv_recv(output) is output
    assert output.finished_recving == {"early"}
    connector.poll_late_recv.assert_not_called()


def _stub_no_forward(monkeypatch, step_output: KVConnectorOutput) -> None:
    @contextmanager
    def fake_get_kv_connector_output(scheduler_output, wait_for_save=True):
        yield step_output

    monkeypatch.setattr(
        KVConnectorModelRunnerMixin,
        "_get_kv_connector_output",
        staticmethod(fake_get_kv_connector_output),
    )
    monkeypatch.setattr(
        mixin_module, "set_forward_context", lambda *args, **kwargs: _null()
    )


@contextmanager
def _null():
    yield


@pytest.mark.parametrize("wait_ms,wait_s", [(None, 0.5), ("80", 0.08)])
def test_empty_step_waits_for_its_loads(monkeypatch, connector, wait_ms, wait_s):
    env = {"UNIFIED_KV_LATE_RECV_POLL": "1"}
    if wait_ms is not None:
        env["UNIFIED_KV_EMPTY_STEP_LOAD_WAIT_MS"] = wait_ms
    _set_env(monkeypatch, **env)
    _stub_no_forward(monkeypatch, KVConnectorOutput(finished_recving={"early"}))

    output = KVConnectorModelRunnerMixin.kv_connector_no_forward(
        SimpleNamespace(), SimpleNamespace()
    )

    assert output.kv_connector_output.finished_recving == {"early", "late"}
    assert output.kv_connector_output.invalid_block_ids == {7}
    connector.poll_late_recv.assert_called_once_with(pytest.approx(wait_s))


def test_empty_step_unchanged_when_off(monkeypatch, connector):
    _set_env(monkeypatch)
    _stub_no_forward(monkeypatch, KVConnectorOutput(finished_recving={"early"}))

    output = KVConnectorModelRunnerMixin.kv_connector_no_forward(
        SimpleNamespace(), SimpleNamespace()
    )

    assert output.kv_connector_output.finished_recving == {"early"}
    connector.poll_late_recv.assert_not_called()


def _bare_runner(step_output: KVConnectorOutput | None) -> GPUModelRunner:
    runner = object.__new__(GPUModelRunner)
    runner.kv_connector_output = step_output
    runner.use_async_scheduling = False
    return runner


def test_non_last_pp_rank_returns_late_loads(monkeypatch, connector):
    """``execute_model_state is None``: a non-final PP rank (or a pooling
    runner) hands back only its connector output."""
    _set_env(monkeypatch, UNIFIED_KV_LATE_RECV_POLL="1")
    runner = _bare_runner(KVConnectorOutput(finished_recving={"early"}))
    runner.execute_model_state = None

    output = runner.sample_tokens(None)

    assert output.kv_connector_output.finished_recving == {"early", "late"}
    assert output.kv_connector_output.invalid_block_ids == {7}
    assert runner.kv_connector_output is None


class _Unpacked(Exception):
    pass


class _StopAtUnpack:
    def __iter__(self):
        raise _Unpacked


def test_last_pp_rank_merges_before_sampling(monkeypatch, connector):
    """The sampling path reads ``self.kv_connector_output`` when it builds
    the step's output; the late loads are in it before sampling starts."""
    _set_env(monkeypatch, UNIFIED_KV_LATE_RECV_POLL="1")
    runner = _bare_runner(KVConnectorOutput(finished_recving={"early"}))
    runner.execute_model_state = _StopAtUnpack()

    with pytest.raises(_Unpacked):
        runner.sample_tokens(None)

    assert runner.kv_connector_output.finished_recving == {"early", "late"}
    assert runner.kv_connector_output.invalid_block_ids == {7}
    connector.poll_late_recv.assert_called_once_with(0.0)
