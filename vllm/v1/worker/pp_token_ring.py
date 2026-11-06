# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sampled-token ring for the V1 model runner's PP decode cadence.

With ``VLLM_V1_PP_DECODE_CADENCE`` the scheduler decodes a request at most
every ``pp_size`` steps, so the token sampled at step T is first read at step
T + pp_size. Each stage records step T's tokens here and consumes them
``pp_size`` steps later. Non-last stages receive them on a side stream over a
dedicated communicator, and the compute stream only waits for that receive
right before the consuming step, so no stage stalls on another's sampling.
"""

from collections import deque
from collections.abc import Container, Mapping
from dataclasses import dataclass

import torch

from vllm import envs
from vllm.distributed.parallel_state import get_pp_group


@dataclass
class PPSampledTokens:
    """Tokens sampled by one step, keyed by that step's batch rows."""

    token_ids: torch.Tensor  # [num_reqs, 1] int32
    # Requests whose sample is real (not a discarded prefill chunk).
    req_id_to_index: dict[str, int]
    # Recorded on the broadcast stream once ``token_ids`` arrived.
    ready: torch.Event | None = None
    # Last stage only: host copy for logits processors needing output ids.
    token_ids_cpu: torch.Tensor | None = None
    token_ids_cpu_ready: torch.Event | None = None


def live_ring_rows(
    entry: PPSampledTokens,
    last_scheduled_step: Mapping[str, int],
    entry_step: int,
    exclude: Container[str],
) -> dict[str, int]:
    """Rows of ``entry`` still valid for their request.

    A row is valid only if its request was last scheduled at ``entry_step``:
    any later schedule (a resumed or re-prefilled request) supersedes it, and
    a finished request has no entry in ``last_scheduled_step``.
    """
    return {
        req_id: row
        for req_id, row in entry.req_id_to_index.items()
        if last_scheduled_step.get(req_id) == entry_step and req_id not in exclude
    }


class PPTokenRing:
    def __init__(self, device: torch.device):
        pp = get_pp_group()
        self.pp_size = pp.world_size
        self.is_last_rank = pp.is_last_rank
        self.last_rank = pp.last_rank
        self.device = device
        self.step = 0
        # Entry pushed at step T is popped at step T + pp_size. None means the
        # step sampled nothing a later step reads.
        self._entries: deque[PPSampledTokens | None] = deque([None] * self.pp_size)
        self.stream = torch.cuda.Stream(device)
        # Its own communicator, so the broadcast never queues behind the
        # stage-to-stage activation transfers on the PP device group.
        self.group = pp.make_sibling_device_group(group_desc="pp_sampled_tokens")
        self._free_events: list[torch.Event] | None = (
            [] if envs.VLLM_STEP_EVENT_POOL else None
        )

    def advance(self) -> PPSampledTokens | None:
        """Start a scheduler step; return the entry of step ``step - pp_size``.

        Must run once per ``execute_model`` call, empty steps included, to stay
        aligned with the scheduler's step counter.
        """
        self.step += 1
        entry = self._entries.popleft()
        self._entries.append(None)
        return entry

    def put(self, entry: PPSampledTokens) -> None:
        self._entries[-1] = entry

    def broadcast(self, token_ids: torch.Tensor) -> None:
        """Last stage: send this step's tokens without blocking compute."""
        assert self.is_last_rank
        main_stream = torch.cuda.current_stream(self.device)
        with torch.cuda.stream(self.stream):
            self.stream.wait_stream(main_stream)
            torch.distributed.broadcast(token_ids, src=self.last_rank, group=self.group)
            token_ids.record_stream(self.stream)

    def receive(self, num_reqs: int) -> tuple[torch.Tensor, torch.Event]:
        """Non-last stage: start receiving this step's tokens."""
        assert not self.is_last_rank
        main_stream = torch.cuda.current_stream(self.device)
        with torch.cuda.stream(self.stream):
            self.stream.wait_stream(main_stream)
            token_ids = torch.empty(
                (num_reqs, 1), dtype=torch.int32, device=self.device
            )
            torch.distributed.broadcast(token_ids, src=self.last_rank, group=self.group)
            free = self._free_events
            if free is None:
                ready = self.stream.record_event()
            else:
                ready = free.pop() if free else torch.cuda.Event()
                ready.record(self.stream)
            token_ids.record_stream(main_stream)
        return token_ids, ready

    def recycle(self, event: torch.Event) -> None:
        """Return a ``receive`` event once a stream wait on it is enqueued."""
        if self._free_events is not None:
            self._free_events.append(event)
