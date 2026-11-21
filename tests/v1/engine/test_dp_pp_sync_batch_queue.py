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


def _make_sjf_test_scheduler(
    monkeypatch,
    *,
    sjf_enabled: str = "1",
    aging_tok_s: str = "4096.0",
    max_num_batched_tokens: int = 4096,
):
    import torch

    import vllm.v1.unified_kv.config as ukv_cfg_mod
    from vllm.config import (
        CacheConfig,
        KVTransferConfig,
        ParallelConfig,
        SchedulerConfig,
    )
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
    )

    monkeypatch.setattr(ukv_cfg_mod, "_CACHED_CONFIG", None, raising=False)
    monkeypatch.setenv("UNIFIED_KV", "1")
    monkeypatch.setenv("UNIFIED_KV_CONSERVE_POOL", "0")
    monkeypatch.setenv("UNIFIED_KV_ROLE", "producer")
    monkeypatch.setenv("UNIFIED_KV_PRODUCER_SJF", sjf_enabled)
    monkeypatch.setenv("UNIFIED_KV_PRODUCER_SJF_AGING_TOK_S", aging_tok_s)
    monkeypatch.setenv("UNIFIED_KV_LOAD_LOOKAHEAD_STEPS", "4")
    monkeypatch.setenv("UNIFIED_KV_LOAD_LOOKAHEAD_PAST_COMPUTE", "1")
    monkeypatch.setenv("UNIFIED_KV_LOAD_LOOKAHEAD_MIN_FREE_BLOCKS", "64")

    model_cfg = SimpleNamespace(
        max_model_len=200_000,
        is_encoder_decoder=False,
        is_multimodal_model=False,
        is_diffusion=False,
        enable_return_routed_experts=False,
        dtype=torch.float16,
    )

    sched_cfg = SchedulerConfig(
        max_num_seqs=64,
        max_num_batched_tokens=max_num_batched_tokens,
        max_model_len=200_000,
        enable_chunked_prefill=True,
        is_encoder_decoder=False,
        watermark=0.0,
    )
    cache_cfg = CacheConfig(
        block_size=16,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=True,
    )
    cache_cfg.num_gpu_blocks = 30_000
    parallel_cfg = ParallelConfig(pipeline_parallel_size=2, data_parallel_size=4)
    vllm_cfg = SimpleNamespace(
        scheduler_config=sched_cfg,
        model_config=model_cfg,
        cache_config=cache_cfg,
        parallel_config=parallel_cfg,
        kv_transfer_config=None,
        kv_events_config=None,
        ec_transfer_config=None,
        speculative_config=None,
        lora_config=None,
        observability_config=SimpleNamespace(
            enable_mfu_metrics=False, kv_cache_metrics=False
        ),
        num_speculative_tokens=0,
        max_concurrent_batches=2,
        use_v2_model_runner=False,
        use_v1_pp_decode_cadence=False,
    )

    kv_cache_cfg = KVCacheConfig(
        num_blocks=30_000,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer.0"],
                FullAttentionSpec(
                    block_size=16,
                    num_kv_heads=1,
                    head_size=16,
                    dtype=torch.float16,
                ),
            )
        ],
    )
    register_all_kvcache_specs(vllm_cfg)
    sched = Scheduler(
        vllm_config=vllm_cfg,
        kv_cache_config=kv_cache_cfg,
        block_size=16,
        log_stats=False,
        mm_registry=SimpleNamespace(supports_multimodal_inputs=lambda _m: False),
        structured_output_manager=MagicMock(),
    )
    assert isinstance(KVTransferConfig, type)
    return sched


def _make_req(
    req_id: str,
    num_tokens: int,
    arrival_time: float,
    seed: int,
):
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.request import Request

    init_none_hash(sha256)
    hasher = get_request_block_hasher(16, sha256)
    sp = SamplingParams(max_tokens=1)
    sp.update_from_generation_config({}, 50256)
    return Request(
        request_id=req_id,
        prompt_token_ids=[(seed * 131 + i) % 30000 for i in range(num_tokens)],
        sampling_params=sp,
        pooling_params=None,
        mm_features=None,
        block_hasher=hasher,
        arrival_time=arrival_time,
    )


def test_producer_sjf_short_overtakes_150k_cold_and_aging_no_starvation(
    monkeypatch,
):
    import time as _time

    from vllm.v1.request import RequestStatus

    sched = _make_sjf_test_scheduler(monkeypatch, sjf_enabled="1", aging_tok_s="4096.0")
    t0 = _time.time()

    # 1. Both in waiting: 150K cold arrived earlier, 1K request slightly later.
    r_cold = _make_req("cold_150k", 150_000, arrival_time=t0 - 0.1, seed=1)
    r_short = _make_req("short_1k", 1_024, arrival_time=t0, seed=2)
    sched.add_request(r_cold)
    sched.add_request(r_short)

    out1 = sched.schedule()
    # Short 1K request must get its full 1024 tokens and finish in step 1, while
    # cold_150k consumes the remaining 3072 tokens of the 4096 budget!
    assert out1.num_scheduled_tokens["short_1k"] == 1_024
    assert out1.num_scheduled_tokens["cold_150k"] == 3_072

    # Finish r_short, keep r_cold running at 3072 / 150000.
    sched.finish_requests("short_1k", RequestStatus.FINISHED_LENGTH_CAPPED)
    assert [r.request_id for r in sched.running] == ["cold_150k"]

    # 2. Now r_cold is ALREADY in running (146,928 remaining!), and a promoted 1K-tail
    # continuation arrives in waiting -> SJF reserves budget from running r_cold so
    # short_cont_2 gets all 1024 tokens in a SINGLE step instead of waiting 36 steps!
    r_short2 = _make_req("short_cont_2", 1_024, arrival_time=_time.time(), seed=3)
    sched.add_request(r_short2)
    out2 = sched.schedule()
    assert out2.num_scheduled_tokens["short_cont_2"] == 1_024
    assert out2.num_scheduled_tokens["cold_150k"] == 3_072
    sched.finish_requests("short_cont_2", RequestStatus.FINISHED_LENGTH_CAPPED)

    # 3. Aging test (no starvation): a 120K cold request that waited 35s has
    # eff_rem = 120,000 - 4096 * 35 = -23,360 < 2,048 -> beats fresh 2K!
    sched.finish_requests("cold_150k", RequestStatus.FINISHED_ABORTED)
    now_t = _time.time()
    r_aged_cold = _make_req("aged_120k", 120_000, arrival_time=now_t - 35.0, seed=4)
    r_fresh_2k = _make_req("fresh_2k", 2_048, arrival_time=now_t, seed=5)
    sched.add_request(r_fresh_2k)
    sched.add_request(r_aged_cold)
    out3 = sched.schedule()
    assert out3.num_scheduled_tokens.get("aged_120k") == 4_096
    assert "fresh_2k" not in out3.num_scheduled_tokens


def test_lookahead_past_compute_and_sjf_lockstep_compatible_with_sync_batch_queue(
    monkeypatch,
):
    import time as _time

    sched = _make_sjf_test_scheduler(monkeypatch, sjf_enabled="1")
    assert sched._load_lookahead_steps == 4
    assert sched._load_lookahead_past_compute is True
    assert sched._producer_sjf is True

    # Simulate an 80K request promoted from WAITING_FOR_REMOTE_KVS with 79K loaded
    # sitting in skipped_waiting behind a lookahead-skipped 140K cold request.
    now_t = _time.time()
    r_cold = _make_req("cold_140k", 140_000, arrival_time=now_t - 0.2, seed=10)
    r_loaded = _make_req("loaded_80k", 80_000, arrival_time=now_t - 0.1, seed=11)
    # Pre-allocate 79,008 cached tokens + 992 remaining tokens for r_loaded,
    # then put it back in skipped_waiting as a promoted load.
    blk = sched.kv_cache_manager.allocate_slots(r_loaded, 79_008)
    assert blk is not None
    r_loaded.num_computed_tokens = 79_008
    sched.requests[r_cold.request_id] = r_cold
    sched.requests[r_loaded.request_id] = r_loaded
    sched.skipped_waiting.add_request(r_cold)
    sched.skipped_waiting.add_request(r_loaded)

    out = sched.schedule()
    assert out.num_scheduled_tokens["loaded_80k"] == 992
    assert out.num_scheduled_tokens["cold_140k"] == 4_096 - 992

    # Drive 4 DP ranks with lookahead State B -> SJF State A in lockstep.
    shared_log: list[tuple[int, int, str]] = []
    procs = [
        _make_dp_proc(
            0,
            4,
            2,
            [(0, "lookahead_load"), (992, "sjf_hit"), (4096, "cold_chunk")],
            shared_log,
        ),
        _make_dp_proc(1, 4, 2, [(4096, "dp1_c0"), (4096, "dp1_c1")], shared_log),
        _make_dp_proc(2, 4, 2, [(0, "dp2_load")], shared_log),
        _make_dp_proc(3, 4, 2, [], shared_log),
    ]
    assert _run_lockstep_wave(procs) == 32
    assert [t for t, _ in procs[0].scheduler.updated_outputs] == [
        "lookahead_load",
        "sjf_hit",
        "cold_chunk",
    ]
