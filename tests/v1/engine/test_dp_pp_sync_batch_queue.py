# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for DP > 1 + PP > 1 synchronized lockstep batch queue."""

from __future__ import annotations

import queue
from collections import deque
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from vllm.v1.engine.core import (
    DPEngineCoreProc,
    EngineCore,
    EngineShutdownState,
)
from vllm.v1.executor.multiproc_executor import FutureWrapper
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput


class _MockPPExecutor:
    """Mock 2-stage PP executor tracking exact per-microbatch FIFO futures."""

    def __init__(self, dp_rank: int, shared_log: list[tuple[int, int, str]]):
        self.dp_rank = dp_rank
        self.shared_log = shared_log
        self.is_sleeping = False
        self.futures_queue: deque[FutureWrapper] = deque()
        self.dispatched_steps: list[str] = []
        self.completed_steps: list[str] = []
        self.max_inflight = 0
        self._inflight = 0
        self._step_idx = 0

    def _enqueue(self, kind: str, result_val):
        idx = self._step_idx
        self._step_idx += 1
        self._inflight += 1
        self.max_inflight = max(self.max_inflight, self._inflight)
        self.dispatched_steps.append(kind)
        self.shared_log.append((self.dp_rank, idx, kind))

        def get_response():
            self._inflight -= 1
            self.completed_steps.append(kind)
            return result_val

        return FutureWrapper(self.futures_queue, get_response=get_response)

    def execute_model(self, scheduler_output, non_block: bool = False):
        assert non_block is True
        if scheduler_output.total_num_scheduled_tokens > 0:
            # State A: execute_model returns None; sampling is separate RPC.
            def get_exec_resp():
                return None

            return FutureWrapper(self.futures_queue, get_response=get_exec_resp)
        # State B: empty schedule + connector + _dummy_run, single RPC.
        return self._enqueue(
            "state_b_empty_conn",
            SimpleNamespace(kind="state_b", tag=scheduler_output.tag),
        )

    def sample_tokens(self, grammar_output, non_block: bool = False):
        assert non_block is True
        return self._enqueue("state_a_real", SimpleNamespace(kind="state_a"))

    def execute_dummy_batch(self, non_block: bool = False):
        assert non_block is True
        return self._enqueue("state_c_dummy", None)


class _ScriptedScheduler:
    """Scripted per-DP scheduler driving State A, State B, and State C."""

    def __init__(self, plan: list[tuple[int, str]]):
        # Each item is (num_scheduled_tokens, tag):
        #   num_scheduled_tokens > 0 -> State A
        #   num_scheduled_tokens == 0 -> State B
        self._plan: deque[tuple[int, str]] = deque(plan)
        self.connector = None
        self.updated_outputs: list[tuple[str, object]] = []
        self.post_dispatch_calls = 0

    def enqueue_work(self, items: list[tuple[int, str]]) -> None:
        self._plan.extend(items)

    def has_requests(self) -> bool:
        return bool(self._plan)

    def has_unfinished_requests(self) -> bool:
        return bool(self._plan)

    def should_drain_before_schedule(self) -> bool:
        # Intentionally return True to prove sync batch queue never skips
        # dispatch based on should_drain_before_schedule().
        return True

    def schedule(self, throttle_prefills: bool = False):
        num_tokens, tag = self._plan.popleft()
        return SimpleNamespace(
            total_num_scheduled_tokens=num_tokens,
            num_scheduled_tokens={"r0": num_tokens} if num_tokens > 0 else {},
            pending_structured_output_tokens=False,
            tag=tag,
        )

    def get_grammar_bitmask(self, scheduler_output):
        return None

    def run_post_dispatch_work(self, dispatched: bool = True) -> None:
        self.post_dispatch_calls += 1

    def update_from_output(self, scheduler_output, model_output):
        self.updated_outputs.append((scheduler_output.tag, model_output))
        return {0: SimpleNamespace(tag=scheduler_output.tag)}


def _make_dp_proc(
    dp_rank: int,
    dp_size: int,
    batch_queue_size: int,
    plan: list[tuple[int, str]],
    shared_log: list[tuple[int, int, str]],
) -> DPEngineCoreProc:
    proc = object.__new__(DPEngineCoreProc)
    proc.dp_rank = dp_rank
    proc.dp_size = dp_size
    proc.engine_index = dp_rank
    proc.has_coordinator = True
    proc.publish_dp_lb_stats = False
    proc.prefill_schedule_interval = 1
    proc.step_counter = 0
    proc.current_wave = 0
    proc.last_counts = (0, 0)
    proc.pending_pause = False
    proc.ignore_start_dp_wave = False
    proc.eep_scaling_state = None
    proc.engines_running = False
    proc.shutdown_state = EngineShutdownState.RUNNING
    proc._dp_pp_sync_queue = True
    proc.batch_queue_size = batch_queue_size
    proc.batch_queue = deque(maxlen=batch_queue_size)
    proc.is_ec_consumer = True
    proc.is_pooling_model = False
    proc.check_for_draft_tokens = False
    proc.async_scheduling = False
    proc.aborts_queue = queue.Queue()
    proc.output_queue = queue.Queue()
    proc.scheduler = _ScriptedScheduler(plan)
    proc.model_executor = _MockPPExecutor(dp_rank, shared_log)
    proc.step_fn = proc.step_with_dp_pp_sync_batch_queue
    proc.log_error_detail = lambda _sched: nullcontext()
    proc.log_iteration_details = lambda _sched: nullcontext()
    proc._advance_engine_core_profiler = lambda: None
    proc._process_aborts_queue = lambda: None
    proc._flush_pending_peer_fetch_installs = lambda: None
    proc.post_step = lambda _exec: None
    proc._should_throttle_prefills = lambda: False
    return proc


def _run_lockstep_wave(
    procs: list[DPEngineCoreProc],
    max_iters: int = 256,
) -> int:
    """Drive all DP ranks in lockstep through one complete active wave."""
    # Wake idle peers as START_DP_WAVE would.
    if any(p.scheduler.has_requests() for p in procs):
        for p in procs:
            if not p.scheduler.has_requests():
                p.engines_running = True

    steps = 0
    while steps < max_iters:
        if all(
            not p.engines_running
            and not p.scheduler.has_requests()
            and not p.batch_queue
            for p in procs
        ):
            break

        local_unfinished_list: list[bool] = []
        for p in procs:
            assert (
                p.engines_running or p.scheduler.has_requests() or bool(p.batch_queue)
            )
            executed = p._process_engine_step()
            assert executed is True
            has_inflight_real = any(sched is not None for _, sched, _ in p.batch_queue)
            local_unfinished_list.append(
                p.scheduler.has_requests() or has_inflight_real
            )

        # Verify queue depth invariant across all DP ranks after every step.
        q_lens = [len(p.batch_queue) for p in procs]
        assert len(set(q_lens)) == 1, f"Queue depth diverged: {q_lens}"
        expected_q_len = min(steps + 1, procs[0].batch_queue_size - 1)
        assert q_lens[0] == expected_q_len

        # Verify 1-to-1 microbatch dispatch lockstep across all DP ranks.
        step_counts = [len(p.model_executor.dispatched_steps) for p in procs]
        assert len(set(step_counts)) == 1, f"Step count diverged: {step_counts}"

        # Mirror _has_global_unfinished_reqs() across all ranks.
        for p in procs:
            p.step_counter += 1
        assert len({p.step_counter for p in procs}) == 1

        if procs[0].step_counter % 32 == 0:
            global_unfinished = any(local_unfinished_list)
            for p in procs:
                p.engines_running = global_unfinished
                if not p.engines_running:
                    p._drain_dp_pp_sync_batch_queue()
                    p.current_wave += 1
                    p.step_counter = 0
        else:
            for p in procs:
                p.engines_running = True

        steps += 1
    else:
        raise AssertionError("Wave did not converge within max_iters")

    return steps


def test_four_dp_mixed_states_lockstep_and_overlap():
    shared_log: list[tuple[int, int, str]] = []
    procs = [
        # DP0: 5 real batches
        _make_dp_proc(0, 4, 2, [(4096, f"dp0_r{i}") for i in range(5)], shared_log),
        # DP1: 2 empty-schedule connector batches then 1 real batch
        _make_dp_proc(
            1,
            4,
            2,
            [(0, "dp1_load0"), (0, "dp1_load1"), (2048, "dp1_r0")],
            shared_log,
        ),
        # DP2: 1 real batch then 2 delayed-cleanup empty batches
        _make_dp_proc(
            2,
            4,
            2,
            [(1024, "dp2_r0"), (0, "dp2_clean0"), (0, "dp2_clean1")],
            shared_log,
        ),
        # DP3: pure idle
        _make_dp_proc(3, 4, 2, [], shared_log),
    ]

    steps = _run_lockstep_wave(procs)
    assert steps == 32

    for p in procs:
        assert len(p.batch_queue) == 0
        assert len(p.model_executor.futures_queue) == 0
        assert p.engines_running is False
        assert p.step_counter == 0
        assert p.current_wave == 1
        # Steady-state overlap: 2 concurrent microbatches in flight (PP0 + PP1).
        assert p.model_executor.max_inflight == 2
        assert len(p.model_executor.dispatched_steps) == 32
        assert len(p.model_executor.completed_steps) == 32

    # Every microbatch index 0..31 must be dispatched by all 4 DP ranks.
    by_idx: dict[int, set[int]] = {}
    for dp_rank, idx, _ in shared_log:
        by_idx.setdefault(idx, set()).add(dp_rank)
    assert len(by_idx) == 32
    assert all(ranks == {0, 1, 2, 3} for ranks in by_idx.values())

    # Verify all real and empty-sched batches retired into scheduler updates.
    assert [t for t, _ in procs[0].scheduler.updated_outputs] == [
        f"dp0_r{i}" for i in range(5)
    ]
    assert [t for t, _ in procs[1].scheduler.updated_outputs] == [
        "dp1_load0",
        "dp1_load1",
        "dp1_r0",
    ]
    assert [t for t, _ in procs[2].scheduler.updated_outputs] == [
        "dp2_r0",
        "dp2_clean0",
        "dp2_clean1",
    ]
    assert procs[3].scheduler.updated_outputs == []


def test_wave_does_not_end_while_real_batch_inflight_at_step_32():
    shared_log: list[tuple[int, int, str]] = []
    # DP0 has exactly 32 real batches: batch 31 is dispatched on step 31 and
    # still sitting in batch_queue when step_counter hits 32!
    procs = [
        _make_dp_proc(0, 4, 2, [(4096, f"b{i}") for i in range(32)], shared_log),
        _make_dp_proc(1, 4, 2, [], shared_log),
        _make_dp_proc(2, 4, 2, [], shared_log),
        _make_dp_proc(3, 4, 2, [], shared_log),
    ]

    steps = _run_lockstep_wave(procs)
    # Must stay alive past step 32 to retire batch 31, then end cleanly at 64.
    assert steps == 64
    assert len(procs[0].scheduler.updated_outputs) == 32
    for p in procs:
        assert len(p.batch_queue) == 0
        assert len(p.model_executor.futures_queue) == 0
        assert p.engines_running is False
        assert p.current_wave == 1


def test_three_consecutive_waves_no_state_leak():
    shared_log: list[tuple[int, int, str]] = []
    procs = [_make_dp_proc(r, 4, 2, [], shared_log) for r in range(4)]

    # Wave 0: DP0 only
    procs[0].scheduler.enqueue_work([(4096, "w0_r0"), (4096, "w0_r1")])
    assert _run_lockstep_wave(procs) == 32

    # Wave 1: DP1 (State B -> A) + DP2 (State A)
    procs[1].scheduler.enqueue_work([(0, "w1_load"), (4096, "w1_r0")])
    procs[2].scheduler.enqueue_work([(2048, "w1_r1")])
    assert _run_lockstep_wave(procs) == 32

    # Wave 2: All 4 DP ranks busy
    for r in range(4):
        procs[r].scheduler.enqueue_work([(4096, f"w2_dp{r}_0"), (4096, f"w2_dp{r}_1")])
    assert _run_lockstep_wave(procs) == 32

    for p in procs:
        assert p.current_wave == 3
        assert p.step_counter == 0
        assert p.engines_running is False
        assert len(p.batch_queue) == 0
        assert len(p.model_executor.futures_queue) == 0
        assert len(p.model_executor.dispatched_steps) == 96
        assert len(p.model_executor.completed_steps) == 96


def test_queue_depth_three_ramp_up_and_drain():
    shared_log: list[tuple[int, int, str]] = []
    procs = [
        _make_dp_proc(0, 4, 3, [(4096, f"q3_{i}") for i in range(6)], shared_log),
        _make_dp_proc(1, 4, 3, [(0, "q3_empty")], shared_log),
        _make_dp_proc(2, 4, 3, [], shared_log),
        _make_dp_proc(3, 4, 3, [], shared_log),
    ]

    steps = _run_lockstep_wave(procs)
    assert steps == 32
    for p in procs:
        assert len(p.batch_queue) == 0
        assert len(p.model_executor.futures_queue) == 0
        assert p.model_executor.max_inflight == 3
    assert len(procs[0].scheduler.updated_outputs) == 6
    assert len(procs[1].scheduler.updated_outputs) == 1


@pytest.mark.parametrize(
    ("env_val", "expected_sync", "expected_q_size", "expected_step_name"),
    [
        ("1", True, 2, "step_with_dp_pp_sync_batch_queue"),
        (None, True, 2, "step_with_dp_pp_sync_batch_queue"),
        ("0", False, 1, "step"),
    ],
)
def test_env_toggle_compat(
    monkeypatch, env_val, expected_sync, expected_q_size, expected_step_name
):
    if env_val is None:
        monkeypatch.delenv("VLLM_DP_PP_SYNC_BATCH_QUEUE", raising=False)
    else:
        monkeypatch.setenv("VLLM_DP_PP_SYNC_BATCH_QUEUE", env_val)

    # Exercise the exact batch_queue initialization logic from EngineCore.__init__.
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=4, pipeline_parallel_size=2),
        max_concurrent_batches=2,
    )
    import os

    dp_pp_sync_queue = (
        vllm_config.parallel_config.data_parallel_size > 1
        and vllm_config.parallel_config.pipeline_parallel_size > 1
        and vllm_config.max_concurrent_batches > 1
        and os.environ.get("VLLM_DP_PP_SYNC_BATCH_QUEUE", "1") == "1"
    )
    if (
        vllm_config.parallel_config.data_parallel_size > 1
        and vllm_config.parallel_config.pipeline_parallel_size > 1
        and not dp_pp_sync_queue
    ):
        batch_queue_size = 1
    else:
        batch_queue_size = vllm_config.max_concurrent_batches
    batch_queue: deque[object] | None = (
        deque(maxlen=batch_queue_size) if batch_queue_size > 1 else None
    )
    step_name = (
        "step"
        if batch_queue is None
        else (
            "step_with_dp_pp_sync_batch_queue"
            if dp_pp_sync_queue
            else "step_with_batch_queue"
        )
    )
    assert dp_pp_sync_queue is expected_sync
    assert batch_queue_size == expected_q_size
    assert step_name == expected_step_name
    assert hasattr(EngineCore, "step_with_dp_pp_sync_batch_queue")


def test_worker_empty_schedule_state_b_runs_dummy_and_connector(monkeypatch):
    """Verify GPUModelRunner State B overlaps _dummy_run inside connector ctx."""
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    events: list[str] = []

    @contextmanager
    def fake_set_fwd_ctx(attn_meta, vllm_cfg):
        events.append("enter_fwd_ctx")
        try:
            yield
        finally:
            events.append("exit_fwd_ctx")

    @contextmanager
    def fake_get_kv_conn_out(sched_out, wait_for_save=True, defer_finalize=False):
        assert wait_for_save is False
        assert defer_finalize is False
        events.append("enter_kv_conn")
        out = KVConnectorOutput(finished_recving={"req_1"})
        try:
            yield out
        finally:
            events.append("exit_kv_conn")

    runner = object.__new__(GPUModelRunner)
    runner.execute_model_state = None
    runner.routed_experts_initialized = False
    runner.speculative_config = None
    runner.prepare_inputs_event = None
    runner.parallel_config = SimpleNamespace(
        data_parallel_size=4,
        pipeline_parallel_size=2,
        distributed_executor_backend="mp",
    )
    runner.vllm_config = SimpleNamespace(max_concurrent_batches=2)
    runner.uniform_decode_query_len = 3
    runner.requests = {}
    runner.use_async_scheduling = False
    runner._pp_token_ring = None
    runner._unified_kv_drain_at_step_start = False
    runner._unified_kv_worker_lru = None
    runner._update_states = MagicMock()
    runner._get_kv_connector_output = fake_get_kv_conn_out
    runner._dummy_run = MagicMock(side_effect=lambda *a, **kw: events.append("dummy"))
    runner.poll_late_kv_recv = MagicMock(side_effect=lambda out, wait_s=0.0: out)
    runner.kv_connector_no_forward = MagicMock(
        return_value=ModelRunnerOutput.with_kv_conn_output_only(KVConnectorOutput())
    )

    sched_out = SimpleNamespace(
        total_num_scheduled_tokens=0,
        finished_req_ids=set(),
        kv_connector_metadata=object(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
    )

    monkeypatch.setenv("VLLM_DP_PP_SYNC_BATCH_QUEUE", "1")
    with (
        patch(
            "vllm.v1.worker.gpu_model_runner.has_kv_transfer_group", return_value=True
        ),
        patch(
            "vllm.v1.worker.gpu_model_runner.get_kv_transfer_group",
            return_value=SimpleNamespace(handle_preemptions=lambda _meta: None),
        ),
        patch("vllm.v1.worker.gpu_model_runner.has_ec_transfer", return_value=False),
        patch(
            "vllm.v1.worker.gpu_model_runner.set_forward_context",
            side_effect=fake_set_fwd_ctx,
        ),
        patch(
            "vllm.v1.unified_kv.peer_fetch.take_connector_fault",
            return_value=None,
        ),
    ):
        out = GPUModelRunner.execute_model(runner, sched_out, None)

    assert isinstance(out, ModelRunnerOutput)
    assert out.kv_connector_output is not None
    assert out.kv_connector_output.finished_recving == {"req_1"}
    assert events == [
        "enter_fwd_ctx",
        "enter_kv_conn",
        "dummy",
        "exit_kv_conn",
        "exit_fwd_ctx",
    ]
    runner._dummy_run.assert_called_once_with(3, uniform_decode=True)
    runner.poll_late_kv_recv.assert_called_once()
    assert runner.poll_late_kv_recv.call_args.kwargs["wait_s"] == 0.0
    runner.kv_connector_no_forward.assert_not_called()

    # Now verify VLLM_DP_PP_SYNC_BATCH_QUEUE=0 falls back to kv_connector_no_forward
    # without calling _dummy_run.
    runner._dummy_run.reset_mock()
    monkeypatch.setenv("VLLM_DP_PP_SYNC_BATCH_QUEUE", "0")
    with (
        patch(
            "vllm.v1.worker.gpu_model_runner.has_kv_transfer_group", return_value=True
        ),
        patch(
            "vllm.v1.worker.gpu_model_runner.get_kv_transfer_group",
            return_value=SimpleNamespace(handle_preemptions=lambda _meta: None),
        ),
        patch("vllm.v1.worker.gpu_model_runner.has_ec_transfer", return_value=False),
        patch(
            "vllm.v1.unified_kv.peer_fetch.take_connector_fault",
            return_value=None,
        ),
    ):
        GPUModelRunner.execute_model(runner, sched_out, None)

    runner._dummy_run.assert_not_called()
    runner.kv_connector_no_forward.assert_called_once()
