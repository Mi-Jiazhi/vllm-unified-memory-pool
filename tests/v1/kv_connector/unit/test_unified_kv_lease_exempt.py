# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Unified-KV NIXL lease exemption (renewal instead of expiry).

A unified-KV partial-residency request's producer blocks back on-demand
fetches for the whole decode, so the NIXL lease must renew — not release —
while the peer-fetch binding is live; the consumer's terminal notification
ends the transfer. See base_worker._expire_leased_sends.
"""

from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    _MAX_UNIFIED_KV_LEASE_RENEWALS,
    NixlBaseConnectorWorker,
)


class _StatsStub:
    def __init__(self):
        self.expired = 0

    def record_kv_expired_req(self):
        self.expired += 1


def _make_worker():
    worker = object.__new__(NixlBaseConnectorWorker)
    worker._reqs_to_send = {}
    worker._reqs_to_process = set()
    worker._unified_kv_lease_exempt = set()
    worker._unified_kv_lease_renewals = {}
    worker._lease_extension = 20.0
    worker.consumer_notification_counts_by_req = {}
    worker.xfer_stats = _StatsStub()
    return worker


def test_exempt_request_is_renewed_not_released():
    worker = _make_worker()
    worker._reqs_to_send["req-ukv"] = 0.0
    worker._reqs_to_process.add("req-ukv")
    worker._unified_kv_lease_exempt = {"req-ukv"}
    done = set()

    worker._expire_leased_sends(now=100.0, done_sending=done)

    assert not done
    assert "req-ukv" in worker._reqs_to_send
    assert worker._reqs_to_send["req-ukv"] == 120.0
    assert "req-ukv" in worker._reqs_to_process
    assert worker._unified_kv_lease_renewals["req-ukv"] == 1
    assert worker.xfer_stats.expired == 0


def test_non_exempt_request_expires_normally():
    worker = _make_worker()
    worker._reqs_to_send["req-plain"] = 0.0
    worker._reqs_to_process.add("req-plain")
    done = set()

    worker._expire_leased_sends(now=100.0, done_sending=done)

    assert done == {"req-plain"}
    assert "req-plain" not in worker._reqs_to_send
    assert "req-plain" not in worker._reqs_to_process
    assert worker.xfer_stats.expired == 1


def test_renewal_is_bounded():
    worker = _make_worker()
    worker._reqs_to_send["req-ukv"] = 0.0
    worker._reqs_to_process.add("req-ukv")
    worker._unified_kv_lease_exempt = {"req-ukv"}
    worker._unified_kv_lease_renewals["req-ukv"] = (
        _MAX_UNIFIED_KV_LEASE_RENEWALS
    )
    done = set()

    worker._expire_leased_sends(now=100.0, done_sending=done)

    assert done == {"req-ukv"}
    assert "req-ukv" not in worker._reqs_to_send
    assert worker.xfer_stats.expired == 1


def test_request_expires_once_exempt_is_dropped():
    """A retired binding stops shielding the request on a later lease run."""
    worker = _make_worker()
    worker._reqs_to_send["req-ukv"] = 0.0
    worker._reqs_to_process.add("req-ukv")
    worker._unified_kv_lease_exempt = set()  # binding retired upstream
    worker._unified_kv_lease_renewals["req-ukv"] = 3
    done = set()

    worker._expire_leased_sends(now=100.0, done_sending=done)

    assert done == {"req-ukv"}
    assert "req-ukv" not in worker._reqs_to_send
    assert "req-ukv" not in worker._unified_kv_lease_renewals
