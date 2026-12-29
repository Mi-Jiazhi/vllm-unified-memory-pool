# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Producer-side request timeline for Unified KV profiling.

``UNIFIED_KV_REQ_TRACE=1`` on a producer logs, as wall seconds:

- ``ukvreq {...}`` once per request when its blocks are freed: arrival,
  admission (``load_admit`` for an async store load, else ``first_compute``),
  ``load_done``, first and last compute step, ``finished``, ``warm_release``
  and ``freed``, with the prompt's local / external / computed tokens.
- ``ukvsched {...}`` once per ``schedule()``: async loads admitted, the
  lookahead tokens left, and why the waiting loop stopped.
- ``ukvstep {...}`` once per ``update_from_output()``: tokens and requests of
  the finished step, and the waiting set by state.
- ``ukvkv {...}`` every ``UNIFIED_KV_KV_CENSUS_EVERY`` ``schedule()`` calls:
  blocks held per pool by request state.
"""

import json
import os
import time
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

ENABLED = os.environ.get("UNIFIED_KV_REQ_TRACE", "0") == "1"
CENSUS_EVERY = int(os.environ.get("UNIFIED_KV_KV_CENSUS_EVERY", "0"))


class UnifiedKVRequestTrace:
    def __init__(self) -> None:
        self._requests: dict[str, dict[str, Any]] = {}

    def _record(self, request: Any) -> dict[str, Any]:
        record = self._requests.get(request.request_id)
        if record is None:
            record = self._requests[request.request_id] = {
                "id": request.request_id,
                "arrival": request.arrival_time,
                "prompt": request.num_prompt_tokens,
                "chunks": 0,
                "computed": 0,
            }
        return record

    def mark(self, request: Any, event: str, **fields: Any) -> None:
        record = self._record(request)
        record.setdefault(event, time.time())
        record.update(fields)

    def compute(self, request: Any, num_tokens: int) -> None:
        record = self._record(request)
        now = time.time()
        record.setdefault("first_compute", now)
        record["last_compute"] = now
        record["chunks"] += 1
        record["computed"] += num_tokens

    def has_event(self, request_id: str, event: str) -> bool:
        record = self._requests.get(request_id)
        return record is not None and event in record

    def emit(self, request: Any) -> None:
        record = self._requests.pop(request.request_id, None)
        if record is None:
            return
        record["freed"] = time.time()
        logger.info("ukvreq %s", json.dumps(record))

    @staticmethod
    def log(kind: str, **fields: Any) -> None:
        fields["t"] = time.time()
        logger.info("%s %s", kind, json.dumps(fields))
