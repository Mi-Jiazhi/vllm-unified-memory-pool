# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sampled-token ring for the V1 model runner's PP decode cadence.

With ``VLLM_V1_PP_DECODE_CADENCE`` the scheduler decodes a request at most
every ``pp_size`` steps, so the token sampled at step T is first read at step
T + pp_size. Each stage records step T's tokens here and consumes them
``pp_size`` steps later. Non-last stages receive them on a side stream over a
dedicated communicator, and the compute stream only waits for that receive
right before the consuming step, so no stage stalls on another's sampling.

With EAGLE-style speculative decoding a step leaves more than one token per
request: the last accepted token, how many tokens were accepted, and the next
drafts. The last stage packs them into one ``[num_reqs, 2 + k]`` int32 tensor
(see ``SPEC_*`` columns) and every stage keeps, per entry, what the async
spec-decode correction of step T + pp_size reads back from step T.
"""

from collections import deque
from collections.abc import Container, Mapping
from dataclasses import dataclass

import torch

from vllm import envs
from vllm.distributed.parallel_state import get_pp_group
from vllm.utils.torch_utils import PIN_MEMORY

# Columns of the packed speculative-decoding ring payload.
SPEC_NEXT_TOKEN_COL = 0
SPEC_VALID_COUNT_COL = 1
SPEC_DRAFTS_COL = 2


@dataclass
class PPSpecState:
    """Step T's async spec-decode state, consumed at step T + pp_size."""

    valid_counts: torch.Tensor  # [num_reqs] int32, accepted tokens + 1
    draft_token_ids: torch.Tensor  # [num_reqs, k] int32
    # This stage's num_computed_tokens of step T, the base the counts add to.
    num_computed_tokens: torch.Tensor  # [num_reqs] int32
    valid_counts_cpu: torch.Tensor  # pinned [>= num_reqs] int32
    valid_counts_cpu_ready: torch.Event
    # Last stage only: draft probabilities for probabilistic rejection.
    draft_probs: torch.Tensor | None = None
    draft_prob_req_ids: list[str] | None = None
    # Last stage only, when step T needed the drafts on the host (output token
    # ids or structured output): their copy and step T's request order.
    draft_token_ids_cpu: torch.Tensor | None = None
    draft_token_ids_cpu_ready: torch.Event | None = None
    draft_token_req_ids: list[str] | None = None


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
    spec: PPSpecState | None = None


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
    def __init__(
        self, device: torch.device, max_num_reqs: int = 0, num_spec_tokens: int = 0
    ):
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
        # Host copies of the accepted counts: an entry's buffer is read at the
        # end of the consuming step's forward, pp_size steps after the put.
        self._counts_cpu = [
            torch.empty(max_num_reqs, dtype=torch.int32, pin_memory=PIN_MEMORY)
            for _ in range(self.pp_size + 1 if max_num_reqs else 0)
        ]
        self._counts_slot = 0
        num_draft_slots = self.pp_size + 1 if max_num_reqs and num_spec_tokens else 0
        self._drafts_cpu = [
            torch.empty(
                (max_num_reqs, num_spec_tokens),
                dtype=torch.int32,
                pin_memory=PIN_MEMORY,
            )
            for _ in range(num_draft_slots)
        ]
        self._drafts_slot = 0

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

    def receive(
        self, num_reqs: int, width: int = 1
    ) -> tuple[torch.Tensor, torch.Event]:
        """Non-last stage: start receiving this step's tokens."""
        assert not self.is_last_rank
        main_stream = torch.cuda.current_stream(self.device)
        with torch.cuda.stream(self.stream):
            self.stream.wait_stream(main_stream)
            token_ids = torch.empty(
                (num_reqs, width), dtype=torch.int32, device=self.device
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

    def counts_to_cpu(
        self, valid_counts: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Event]:
        """Copy accepted counts to a host buffer, ordered after the broadcast.

        The last stage computes the counts on the compute stream; the others
        receive them on the ring stream, which already orders the copy.
        """
        cpu = self._counts_cpu[self._counts_slot]
        self._counts_slot = (self._counts_slot + 1) % len(self._counts_cpu)
        num_reqs = valid_counts.shape[0]
        main_stream = torch.cuda.current_stream(self.device)
        with torch.cuda.stream(self.stream):
            if self.is_last_rank:
                self.stream.wait_stream(main_stream)
            cpu[:num_reqs].copy_(valid_counts, non_blocking=True)
            ready = self.stream.record_event()
            valid_counts.record_stream(self.stream)
        return cpu, ready

    def drafts_to_cpu(
        self, draft_token_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Event]:
        """Last stage: copy drafts to a host buffer kept until the entry is read."""
        assert self.is_last_rank
        cpu = self._drafts_cpu[self._drafts_slot]
        self._drafts_slot = (self._drafts_slot + 1) % len(self._drafts_cpu)
        num_reqs = draft_token_ids.shape[0]
        with torch.cuda.stream(self.stream):
            self.stream.wait_stream(torch.cuda.current_stream(self.device))
            cpu[:num_reqs].copy_(draft_token_ids, non_blocking=True)
            ready = self.stream.record_event()
            draft_token_ids.record_stream(self.stream)
        return cpu[:num_reqs], ready

    def recycle(self, event: torch.Event) -> None:
        """Return a ``receive`` event once a stream wait on it is enqueued."""
        if self._free_events is not None:
            self._free_events.append(event)
