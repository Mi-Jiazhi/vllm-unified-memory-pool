# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The owner-binding gate a handoff export holds while it reads prompt pages."""

import threading

import pytest

from vllm.v1.unified_kv.export_gate import (
    SLOW_EXPORT_S,
    GateState,
    HandoffExportGate,
)

pytestmark = pytest.mark.cpu_test


class _Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def _gate(timeout: float = 60.0) -> tuple[HandoffExportGate, _Clock]:
    clock = _Clock()
    return HandoffExportGate(timeout, clock=clock), clock


def test_gate_state_machine():
    gate, clock = _gate()
    # No hold: binds.
    assert gate.may_bind(7)

    gate.hold(7, "req")
    assert gate.state("req") is GateState.EXPECTED
    assert not gate.may_bind(7)
    assert gate.start("req")
    assert gate.state("req") is GateState.IN_FLIGHT
    assert not gate.may_bind(7)
    # An in-flight copy is never released by time.
    clock.now += 10 * 60.0
    assert not gate.may_bind(7)
    gate.finish("req")
    assert gate.state("req") is GateState.RELEASED
    assert gate.may_bind(7)
    assert gate.may_bind(7)
    # A released request's copy may not start again.
    assert not gate.start("req")

    gate.forget(7)
    assert gate.state("req") is None
    assert len(gate) == 0
    assert gate.may_bind(7)


def test_gate_expected_timeout_releases_and_refuses_the_late_copy():
    gate, clock = _gate(timeout=5.0)
    gate.hold(7, "req")
    clock.now += 4.9
    assert not gate.may_bind(7)
    clock.now += 0.2
    assert gate.may_bind(7)
    assert gate.state("req") is GateState.RELEASED
    assert not gate.start("req")
    # finish() of a copy that never started changes nothing.
    gate.finish("req")
    assert gate.may_bind(7)


def test_gate_copy_that_starts_before_its_hold_keeps_it_in_flight():
    gate, clock = _gate(timeout=5.0)
    assert gate.start("req")
    gate.hold(7, "req")
    assert gate.state("req") is GateState.IN_FLIGHT
    clock.now += 60.0
    assert not gate.may_bind(7)
    gate.finish("req")
    assert gate.may_bind(7)


def test_gate_copy_that_finishes_before_its_hold_lets_the_binding_through():
    gate, _ = _gate()
    assert gate.start("req")
    gate.finish("req")
    gate.hold(7, "req")
    assert gate.may_bind(7)


def test_gate_forget_drops_a_request_retired_mid_copy():
    gate, _ = _gate()
    gate.hold(7, "req")
    assert gate.start("req")
    gate.forget(7)
    gate.finish("req")
    assert len(gate) == 0
    assert gate.may_bind(7)


def test_gate_logs_wait_and_slow_copies(caplog_vllm):
    gate, clock = _gate()
    gate.hold(7, "req")
    assert gate.start("req")
    assert not gate.may_bind(7)
    clock.now += SLOW_EXPORT_S + 1
    assert not gate.may_bind(7)
    assert not gate.may_bind(7)
    gate.finish("req")
    clock.now += 0.5
    assert gate.may_bind(7)
    assert gate.may_bind(7)
    text = caplog_vllm.text
    assert text.count("still reading") == 1
    assert text.count("gate released: request=7 waited_s=31.500") == 1


def test_gate_bypass_never_withholds():
    gate = HandoffExportGate(60.0, bypass=True)
    gate.hold(7, "req")
    assert gate.start("req")
    assert gate.may_bind(7)


def test_gate_concurrent_hold_start_finish_and_bind():
    gate, _ = _gate()
    num = 200
    errors: list[str] = []
    started = threading.Barrier(3)

    def negotiator():
        started.wait()
        for i in range(num):
            gate.hold(i, f"r{i}")
        for i in range(num):
            # Polls until the copy ended; never earlier.
            while not gate.may_bind(i):
                pass
            if gate.state(f"r{i}") is not GateState.RELEASED:
                errors.append(f"bound {i} while {gate.state(f'r{i}')}")

    def sender():
        started.wait()
        for i in range(num):
            assert gate.start(f"r{i}")
            gate.finish(f"r{i}")

    threads = [threading.Thread(target=negotiator), threading.Thread(target=sender)]
    for thread in threads:
        thread.start()
    started.wait()
    for thread in threads:
        thread.join(timeout=30)
    assert not errors
    for i in range(num):
        gate.forget(i)
    assert len(gate) == 0
