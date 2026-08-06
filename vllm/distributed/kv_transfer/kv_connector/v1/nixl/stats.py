# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stats and Prometheus metrics for the NIXL connector."""

import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
    KVConnectorPromMetrics,
    KVConnectorStats,
    PromMetric,
    PromMetricT,
)
from vllm.v1.metrics.utils import create_metric_per_engine
from vllm.v1.unified_kv.admission import UnifiedKVAdmissionRuntimeCounters

if TYPE_CHECKING:
    from vllm.distributed.nixl_utils import nixlXferTelemetry


@dataclass
class NixlKVConnectorStats(KVConnectorStats):
    """Container for transfer performance metrics"""

    def __post_init__(self):
        if not self.data:
            # Empty container init, no data is passed in.
            self.reset()
        else:
            for key in (
                "transfer_duration",
                "post_duration",
                "bytes_transferred",
                "num_descriptors",
                "num_failed_transfers",
                "num_failed_notifications",
                "num_kv_expired_reqs",
                "admission_intervals",
            ):
                self.data.setdefault(key, [])
            self.admission_counters = UnifiedKVAdmissionRuntimeCounters()

    def reset(self):
        # Must be serializable
        self.data: dict[str, list[float | int]] = {
            "transfer_duration": [],
            "post_duration": [],
            "bytes_transferred": [],
            "num_descriptors": [],
            "num_failed_transfers": [],
            "num_failed_notifications": [],
            "num_kv_expired_reqs": [],
            # Serialized CPU-only snapshots from the admission runtime. Keep
            # this optional so stats produced by older workers remain valid.
            "admission_intervals": [],
        }
        self.admission_counters = UnifiedKVAdmissionRuntimeCounters()

    def record_transfer(self, res: "nixlXferTelemetry"):
        # Keep metrics units consistent with rest of the code: time us->s
        self.data["transfer_duration"].append(res.xferDuration / 1e6)
        self.data["post_duration"].append(res.postDuration / 1e6)
        self.data["bytes_transferred"].append(res.totalBytes)
        self.data["num_descriptors"].append(res.descCount)

    def record_failed_transfer(self):
        """Record a failed NIXL transfer operation."""
        self.data["num_failed_transfers"].append(1)

    def record_failed_notification(self):
        """Record a failed NIXL notification (send_notif)."""
        self.data["num_failed_notifications"].append(1)

    def record_kv_expired_req(self):
        """Record a request that had its KV blocks expire."""
        self.data["num_kv_expired_reqs"].append(1)

    def record_admission_candidate(self, count: int = 1) -> None:
        self.admission_counters.record_candidate(count)

    def record_admission_install_ack(self, count: int = 1) -> None:
        self.admission_counters.record_install_ack(count)

    def record_admission_candidate_dedup(self, count: int = 1) -> None:
        self.admission_counters.record_candidate_dedup(count)

    def record_admission_install_ack_dedup(self, count: int = 1) -> None:
        self.admission_counters.record_install_ack_dedup(count)

    def record_admission_worker_copy(
        self, count: int = 1, payload_bytes: int = 0
    ) -> None:
        self.admission_counters.record_worker_copy(count, payload_bytes)

    def record_admission_worker_retained(self, count: int = 1) -> None:
        self.admission_counters.record_worker_retained(count)

    def record_admission_worker_rejected(self, count: int = 1) -> None:
        self.admission_counters.record_worker_rejected(count)

    def record_admission_selection_duplicate_pages(self, count: int = 1) -> None:
        self.admission_counters.record_selection_duplicate_pages(count)

    record_admission_duplicate_read = record_admission_selection_duplicate_pages

    def record_admission_backend_duplicate_reads(self, count: int = 1) -> None:
        self.admission_counters.record_backend_duplicate_reads(count)

    def record_admission_retained_hit(self, count: int = 1) -> None:
        self.admission_counters.record_retained_hit(count)

    def record_admission_retained_release(self, count: int = 1) -> None:
        self.admission_counters.record_retained_release(count)

    def set_admission_retained_occupancy(self, value: int) -> None:
        self.admission_counters.set_retained_occupancy(value)

    def record_admission_interval(
        self, interval: UnifiedKVAdmissionRuntimeCounters | dict[str, int]
    ) -> None:
        if isinstance(interval, dict):
            interval = UnifiedKVAdmissionRuntimeCounters.from_dict(interval)
        if not isinstance(interval, UnifiedKVAdmissionRuntimeCounters):
            raise TypeError("admission interval has an unexpected type")
        if not interval.is_empty():
            self.data["admission_intervals"].append(interval.as_dict())

    def snapshot_admission_interval(self) -> UnifiedKVAdmissionRuntimeCounters:
        interval = self.admission_counters.snapshot()
        self.admission_counters = UnifiedKVAdmissionRuntimeCounters()
        self.record_admission_interval(interval)
        return interval

    record_admission_counters = record_admission_interval
    take_admission_interval = snapshot_admission_interval

    @property
    def admission_intervals(self) -> list[dict[str, int]]:
        return self.data.setdefault("admission_intervals", [])

    # Backward-compatible callback spellings used by connector wrappers.
    record_admission_copy = record_admission_worker_copy
    record_admission_retained = record_admission_worker_retained
    record_admission_rejected = record_admission_worker_rejected
    record_admission_duplicate_reads = record_admission_duplicate_read
    record_admission_retained_hits = record_admission_retained_hit
    record_admission_retained_releases = record_admission_retained_release

    def clone_and_reset(self) -> "NixlKVConnectorStats":
        self.snapshot_admission_interval()
        old = copy.copy(self)
        self.reset()
        return old

    def is_empty(self) -> bool:
        # Do not discard metrics update that are entirely failures related.
        return (
            self.num_successful_transfers == 0
            and len(self.data["num_failed_transfers"]) == 0
            and len(self.data["num_failed_notifications"]) == 0
            and len(self.data["num_kv_expired_reqs"]) == 0
            and not self.data.get("admission_intervals")
            and self.admission_counters.is_empty()
        )

    def aggregate(self, other: KVConnectorStats) -> KVConnectorStats:
        if not other.is_empty():
            for k, v in other.data.items():
                if k == "admission_intervals":
                    continue
                accumulator = self.data.setdefault(k, [])
                assert isinstance(accumulator, list)
                accumulator.extend(v)
            for interval in other.data.get("admission_intervals", ()):
                self.data.setdefault("admission_intervals", []).append(dict(interval))
            other_counters = getattr(other, "admission_counters", None)
            if (
                isinstance(other_counters, UnifiedKVAdmissionRuntimeCounters)
                and not other_counters.is_empty()
            ):
                self.admission_counters.merge(other_counters)
        return self

    def reduce(self) -> dict[str, int | float]:
        # Compute compact representative stats suitable for CLI logging.
        admission = UnifiedKVAdmissionRuntimeCounters()
        for interval in self.data.get("admission_intervals", ()):
            admission.merge(UnifiedKVAdmissionRuntimeCounters.from_dict(interval))
        admission.merge(self.admission_counters)
        if self.num_successful_transfers == 0:
            # CLI logging only reports successful transfers stats. If all requests in
            # the interval were unsuccessful, Prom will report failures stats instead.
            reduced: dict[str, int | float] = {
                "Num successful transfers": 0,
                "Avg xfer time (ms)": 0,
                "P90 xfer time (ms)": 0,
                "Avg post time (ms)": 0,
                "P90 post time (ms)": 0,
                "Avg MB per transfer": 0,
                "Throughput (MB/s)": 0,
                "Avg number of descriptors": 0,
            }
            self._reduce_admission(admission, reduced)
            return reduced

        xfer_time = np.asarray(self.data["transfer_duration"])
        post_time = np.asarray(self.data["post_duration"])
        # Convert to MB for CLI logging.
        mb = np.asarray(self.data["bytes_transferred"]) / 2**20
        descs = np.asarray(self.data["num_descriptors"], dtype=np.uint32)
        n = len(descs)
        assert n == self.num_successful_transfers

        total_mb = mb.sum()
        avg_mb = total_mb / n

        total_time_seconds = xfer_time.sum()
        throughput_mb_s = total_mb / total_time_seconds

        reduced = {
            "Num successful transfers": n,
            "Avg xfer time (ms)": round(xfer_time.mean() * 1e3, 3),
            "P90 xfer time (ms)": round(np.percentile(xfer_time, 90).item() * 1e3, 3),
            "Avg post time (ms)": round(post_time.mean() * 1e3, 3),
            "P90 post time (ms)": round(np.percentile(post_time, 90).item() * 1e3, 3),
            "Avg MB per transfer": round(avg_mb, 3),
            "Throughput (MB/s)": round(throughput_mb_s, 3),
            "Avg number of descriptors": round(descs.mean(), 1),
        }
        self._reduce_admission(admission, reduced)
        return reduced

    @staticmethod
    def _reduce_admission(
        admission: UnifiedKVAdmissionRuntimeCounters, reduced: dict[str, int | float]
    ) -> None:
        if admission.is_empty():
            return
        for name in admission.__dataclass_fields__:
            reduced[f"Admission {name}"] = getattr(admission, name)

    @property
    def num_successful_transfers(self) -> int:
        return len(self.data["transfer_duration"])


class NixlPromMetrics(KVConnectorPromMetrics):
    def __init__(
        self,
        vllm_config: VllmConfig,
        metric_types: dict[type[PromMetric], type[PromMetricT]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ):
        super().__init__(vllm_config, metric_types, labelnames, per_engine_labelvalues)

        buckets = [
            0.001,
            0.005,
            0.01,
            0.025,
            0.05,
            0.075,
            0.1,
            0.2,
            0.3,
            0.5,
            0.75,
            1.0,
            5.0,
        ]
        nixl_histogram_xfer_time = self._histogram_cls(
            name="vllm:nixl_xfer_time_seconds",
            documentation="Histogram of transfer duration for NIXL KV Cache transfers.",
            buckets=buckets[1:],
            labelnames=labelnames,
        )
        self.nixl_histogram_xfer_time = create_metric_per_engine(
            nixl_histogram_xfer_time, self.per_engine_labelvalues
        )
        nixl_histogram_post_time = self._histogram_cls(
            name="vllm:nixl_post_time_seconds",
            documentation="Histogram of transfer post time for NIXL KV"
            " Cache transfers.",
            buckets=buckets,
            labelnames=labelnames,
        )
        self.nixl_histogram_post_time = create_metric_per_engine(
            nixl_histogram_post_time, self.per_engine_labelvalues
        )
        # uniform 2kb to 16gb range
        buckets = [2 ** (10 + i) for i in range(1, 25, 2)]
        nixl_histogram_bytes_transferred = self._histogram_cls(
            name="vllm:nixl_bytes_transferred",
            documentation="Histogram of bytes transferred per NIXL KV Cache transfers.",
            buckets=buckets,
            labelnames=labelnames,
        )
        self.nixl_histogram_bytes_transferred = create_metric_per_engine(
            nixl_histogram_bytes_transferred, self.per_engine_labelvalues
        )
        buckets = [
            10,
            20,
            30,
            50,
            75,
            100,
            200,
            400,
            1000,
            2000,
            4000,
            10000,
            20000,
            50000,
        ]
        nixl_histogram_num_descriptors = self._histogram_cls(
            name="vllm:nixl_num_descriptors",
            documentation="Histogram of number of descriptors per NIXL"
            "  KV Cache transfers.",
            buckets=buckets,
            labelnames=labelnames,
        )
        self.nixl_histogram_num_descriptors = create_metric_per_engine(
            nixl_histogram_num_descriptors, self.per_engine_labelvalues
        )
        counter_nixl_num_failed_transfers = self._counter_cls(
            name="vllm:nixl_num_failed_transfers",
            documentation="Number of failed NIXL KV Cache transfers.",
            labelnames=labelnames,
        )
        self.counter_nixl_num_failed_transfers = create_metric_per_engine(
            counter_nixl_num_failed_transfers, self.per_engine_labelvalues
        )
        counter_nixl_num_failed_notifications = self._counter_cls(
            name="vllm:nixl_num_failed_notifications",
            documentation="Number of failed NIXL KV Cache notifications.",
            labelnames=labelnames,
        )
        self.counter_nixl_num_failed_notifications = create_metric_per_engine(
            counter_nixl_num_failed_notifications, self.per_engine_labelvalues
        )

        counter_nixl_num_kv_expired_reqs = self._counter_cls(
            name="vllm:nixl_num_kv_expired_reqs",
            documentation="Number of requests that had their KV expire. "
            "NOTE: This metric is tracked on the P instance.",
            labelnames=labelnames,
        )
        self.counter_nixl_num_kv_expired_reqs = create_metric_per_engine(
            counter_nixl_num_kv_expired_reqs, self.per_engine_labelvalues
        )

    def observe(self, transfer_stats_data: dict[str, Any], engine_idx: int = 0):
        for prom_obj, list_item_key in zip(
            [
                self.nixl_histogram_xfer_time,
                self.nixl_histogram_post_time,
                self.nixl_histogram_bytes_transferred,
                self.nixl_histogram_num_descriptors,
            ],
            [
                "transfer_duration",
                "post_duration",
                "bytes_transferred",
                "num_descriptors",
            ],
        ):
            for list_item in transfer_stats_data[list_item_key]:
                prom_obj[engine_idx].observe(list_item)
        for counter_obj, counter_item_key in zip(
            [
                self.counter_nixl_num_failed_transfers,
                self.counter_nixl_num_failed_notifications,
                self.counter_nixl_num_kv_expired_reqs,
            ],
            ["num_failed_transfers", "num_failed_notifications", "num_kv_expired_reqs"],
        ):
            for list_item in transfer_stats_data[counter_item_key]:
                counter_obj[engine_idx].inc(list_item)
