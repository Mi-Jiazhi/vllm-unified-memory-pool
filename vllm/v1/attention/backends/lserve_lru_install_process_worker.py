# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Background *CPU* process that runs LServe PK/TMA LRU planning off the decode
critical path.

Division of labor (Plan B: worker owns the book, decode is bookless)
-------------------------------------------------------------------
The heavy, irregular CPU work in the LRU install is the **planning** (victim
selection) and the **book-keeping** (``g_lru_states``: residency + LRU metadata).
Both live only in this process now. The decode process keeps no LRU book at all:

* ``worker`` : owns the authoritative ``g_lru_states``. On each ``seed`` it runs
  ``lru_get_block_rows_for_layer_cpu`` (advancing the book) and publishes the
  per-row *deviation* of the overlaid rows vs the base rows (i.e. the installed
  pages) over a one-way FIFO pipe. On a ``plan`` it selects victims, commits, and
  (after replying) re-runs get_block_rows to publish the post-install deviation.
* ``decode`` : never runs get_block_rows and never commits. It seeds the worker,
  fetches misses into staging, performs the staging->KV device copy, and overlays
  each step's base rows with the latest published deviation map. FIFO ordering on
  the publish pipe keeps decode's overlay map in exact lockstep with the worker's
  book (a seed publishes before its layer's plan), at a bounded ~1-step latency
  that matches the inline/thread modes.

Because the worker never touches GPU memory, it needs **no CUDA IPC, no CUDA
stream, and no GPU** -- it is a plain CPU process (optionally pinned to a
dedicated core).

Note on bindings: the Python wrapper ``lru_plan_installs_from_compact_cpu`` in
``lserve_tma_fetch`` actually routes to the *GPU-inputs* C++ variant (needs CUDA
tensors). This worker therefore calls the true CPU binding
``ext.lru_plan_installs_from_compact_cpu`` directly with CPU int64 tensors.
"""
from __future__ import annotations

import os
import threading
import time
import traceback
from multiprocessing.connection import Connection
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

# Shared-memory buffer (decode -> worker) for the packed plan-request int64
# payload. The small control message (strings + header) still goes over the pipe
# and doubles as the "data ready" signal; only the big packed buffer uses shm to
# avoid pickling/copying it through the pipe. Sized generously; if a request
# exceeds it, that call transparently falls back to sending the tensor on the pipe.
_LRU_REQ_SHM_BYTES = 32 * 1024 * 1024  # 32 MiB -> 4M int64 elements


def _lserve_lru_install_ipc_timeout_s() -> float:
    """Timeout (seconds) for a worker response over the control pipe."""
    try:
        return float(os.environ.get("LSERVE_UNIFIED_KV_LRU_INSTALL_TIMEOUT_S", "60"))
    except ValueError:
        return 60.0


# ---------------------------------------------------------------------------
# Child process
# ---------------------------------------------------------------------------
def _pin_cpu_core(cpu_core: int) -> None:
    """Pin this process to a single CPU core, if supported and requested.

    Under Slurm/srun the process is confined to the job's cpuset, so a requested
    core outside that set cannot be used. In that case we clamp to the highest
    core actually allowed, so the worker still runs on a dedicated-ish core.
    """
    if cpu_core is None or int(cpu_core) < 0:
        return
    cpu_core = int(cpu_core)
    if not hasattr(os, "sched_setaffinity"):
        logger.warning(
            "LServe LRU install worker: CPU pinning requested (core=%d) but "
            "os.sched_setaffinity is unavailable on this platform; skipping.",
            cpu_core,
        )
        return
    try:
        allowed = os.sched_getaffinity(0)
        target = cpu_core
        if cpu_core not in allowed:
            target = max(allowed)
            logger.warning(
                "LServe LRU install worker: requested CPU core %d is outside "
                "the allowed cpuset %s (e.g. Slurm allocation); clamping to %d.",
                cpu_core,
                sorted(allowed),
                target,
            )
        os.sched_setaffinity(0, {target})
        actual = sorted(os.sched_getaffinity(0))
        logger.info(
            "LServe LRU install worker pinned to CPU core(s) %s (requested %d).",
            actual,
            cpu_core,
        )
    except (OSError, ValueError):
        logger.warning(
            "LServe LRU install worker: failed to pin to CPU core %d.",
            cpu_core,
            exc_info=True,
        )


class _WorkerState:
    """Child-process resources for CPU-only LRU planning."""

    def __init__(self) -> None:
        self.ext: Any = None
        self.pending_error: str | None = None
        self.req_shm: Any = None      # attached SharedMemory (decode -> worker)
        self.req_view: Any = None     # numpy int64 view over req_shm
        # Publish channel (worker -> decode): the send end of a FIFO pipe on
        # which we push per-row logical_to_block *deviations* (out_rows vs
        # base_rows). Because the worker owns the authoritative LRU book, decode
        # no longer maintains one -- it just applies these deviations onto its
        # per-step base rows. FIFO ordering keeps decode's overlay map in exact
        # lockstep with this book (seed publishes before its layer's plan).
        self.publish: Any = None
        # (request_id, layer_name, group_idx) -> last deviation dict published,
        # so we only send on change (steady state sends nothing).
        self.last_published: dict[tuple, dict] = {}
        # (layer_name, group_idx) -> last seed msg, so that right after a plan
        # commit we can re-run get_block_rows with the same inputs and publish
        # the post-install deviation immediately (1-step latency, matching the
        # inline/thread modes) instead of waiting for next step's seed.
        self.last_seed: dict[tuple, dict] = {}
        # (layer_name, group_idx) set by _run_plan; drained by the main loop
        # AFTER the plan response is sent, so the extra get_block_rows never adds
        # to decode's blocking collect_plan wait.
        self.post_plan_publish: tuple | None = None
        # Wall-time (µs) of the most recent post-plan get_block_rows re-run. It
        # runs after a plan's response is sent but still occupies the single
        # worker core, so it can delay the NEXT plan. Reported back on the next
        # plan response to see whether this (my Plan B addition) is what fills
        # collect_plan's residual wait, vs pure cross-process scheduling.
        self.last_postplan_us: float | None = None


def _run_init(state: _WorkerState, payload: dict[str, Any]) -> dict:
    """Pin the CPU core, load the LRU extension, attach the request shm."""
    _pin_cpu_core(payload.get("cpu_core", -1))
    from vllm.v1.attention.backends.lserve_tma_fetch import _load_extension

    state.ext = _load_extension()

    # Attach the shared-memory request buffer (best-effort; falls back to pipe).
    shm_name = payload.get("req_shm_name")
    if shm_name:
        try:
            import numpy as np
            from multiprocessing import shared_memory

            state.req_shm = shared_memory.SharedMemory(name=shm_name)
            n_elems = state.req_shm.size // 8  # int64 elements
            state.req_view = np.ndarray(
                (n_elems,), dtype=np.int64, buffer=state.req_shm.buf
            )
        except Exception:
            logger.warning(
                "LServe LRU worker: failed to attach request shm %s; "
                "will use pipe for plan requests.",
                shm_name,
                exc_info=True,
            )
            state.req_shm = None
            state.req_view = None
    return {"type": "ready", "shm_ok": state.req_view is not None}


def _publish_deviations(
    state: _WorkerState,
    request_ids: list[str],
    layer_name: str,
    group_idx: int,
    base_np: Any,
    rows_np: Any,
    row_lengths_np: Any,
    changed: bool,
) -> None:
    """Publish per-row logical_to_block deviations (out_rows vs base_rows).

    A deviation is a ``{logical_page: block_id}`` dict holding exactly the
    positions where the worker's overlaid row differs from the base row decode
    sent -- i.e. the installed pages (and any budget/rebuild effects). With the
    common ``changed == False`` fast path every row's deviation is empty. We only
    send when a row's deviation differs from what we last published for it, so
    steady state produces no traffic.
    """
    if state.publish is None:
        return
    import numpy as np

    for i, rid in enumerate(request_ids):
        key = (rid, layer_name, group_idx)
        length = int(row_lengths_np[i]) if i < len(row_lengths_np) else 0
        if changed and length > 0:
            row = rows_np[i, :length]
            base = base_np[i, :length]
            diff_idx = np.nonzero(row != base)[0]
            dev = {int(p): int(row[p]) for p in diff_idx}
        else:
            dev = {}
        prev = state.last_published.get(key)
        if dev == (prev if prev is not None else {}):
            continue
        try:
            state.publish.send((rid, layer_name, group_idx, dev))
        except Exception:  # noqa: BLE001 - publish is best-effort
            logger.warning(
                "LServe LRU worker: publish of deviation map failed.",
                exc_info=True,
            )
            state.publish = None
            return
        if dev:
            state.last_published[key] = dev
        else:
            state.last_published.pop(key, None)


def _get_block_rows_and_publish(state: _WorkerState, seed_msg: dict[str, Any]) -> None:
    """Run the authoritative C++ get_block_rows and publish its deviations.

    Shared by the seed path and the post-plan re-run. Advancing/keeping the
    worker's book is the same C++ call decode used to make; we now additionally
    diff its overlaid rows against the base rows and publish the compact delta.
    """
    from vllm.v1.attention.backends.lserve_tma_fetch import (
        lru_get_block_rows_for_layer_cpu,
    )

    request_ids = list(seed_msg["request_ids"])
    layer_name = str(seed_msg["layer_name"])
    group_idx = int(seed_msg["group_idx"])
    result = lru_get_block_rows_for_layer_cpu(
        request_ids=request_ids,
        layer_name=layer_name,
        group_idx=group_idx,
        base_rows=seed_msg["base_rows"],
        row_lengths=seed_msg["row_lengths"],
        prompt_lens=seed_msg["prompt_lens"],
        access_steps=seed_msg["access_steps"],
        tokens_per_block=int(seed_msg["tokens_per_block"]),
        local_page_budget=int(seed_msg["local_page_budget"]),
    )
    _publish_deviations(
        state,
        request_ids,
        layer_name,
        group_idx,
        seed_msg["base_rows"].numpy(),
        result["rows"].numpy(),
        seed_msg["row_lengths"].numpy(),
        bool(result["changed"]),
    )


def _run_seed(state: _WorkerState, msg: dict[str, Any]) -> None:
    """Replay get_block_rows to sync the mirror book and publish deviations.

    The overlaid rows drive two things now: (1) they keep the worker's
    authoritative ``g_lru_states`` in sync (its side effect), and (2) their
    deviation from base is published to decode, which no longer runs
    get_block_rows itself. We also cache the seed inputs so a subsequent plan can
    re-run get_block_rows post-commit and publish the install immediately.
    """
    import torch

    try:
        state.last_seed[(str(msg["layer_name"]), int(msg["group_idx"]))] = msg
        _get_block_rows_and_publish(state, msg)
    except BaseException as exc:  # noqa: BLE001 - surfaced on next drain/plan
        logger.exception("LServe LRU seed (get_block_rows) failed in worker.")
        if state.pending_error is None:
            state.pending_error = f"{exc!r}\n{traceback.format_exc()}"
    _ = torch  # keep import local/consistent with other handlers


def _run_plan(state: _WorkerState, msg: dict[str, Any]) -> dict:
    """Plan installs against the mirror book, commit them, return the plan.

    Calls the true CPU binding ``lru_plan_installs_from_compact_cpu`` (CPU int64
    inputs) directly, then commits so the worker book advances in lockstep with
    decode (which commits the same plan). Returns the compact fields decode needs
    to copy (target_block_ids / staging_indices grouped per request) plus a small
    summary.
    """
    import torch

    ext = state.ext
    request_ids = [str(r) for r in msg["request_ids"]]
    layer_name = str(msg["layer_name"])
    group_idx = int(msg["group_idx"])

    # Unpack the single packed int64 buffer (one D2H on decode side) back into
    # the 6 tensors the CPU planner needs, using the header shapes. Order must
    # match the decode-side packing.
    # The packed int64 payload comes either via shared memory (preferred: the
    # control msg carries only a length + shapes) or inline over the pipe.
    if msg.get("use_shm") and state.req_view is not None:
        req_len = int(msg["req_len"])
        packed = torch.from_numpy(state.req_view[:req_len].copy())  # copy out of shm
    else:
        packed = msg["packed"]
    nr = int(msg["num_rows"])
    rb = int(msg["remote_budget"])
    lb = int(msg["local_budget"])
    o = 0
    context_lens = packed[o:o + nr].contiguous(); o += nr
    remote_page_counts = packed[o:o + nr].contiguous(); o += nr
    local_page_counts = packed[o:o + nr].contiguous(); o += nr
    remote_page_ids = packed[o:o + nr * rb].reshape(nr, rb).contiguous(); o += nr * rb
    remote_page_table = packed[o:o + nr * rb].reshape(nr, rb).contiguous(); o += nr * rb
    local_page_ids = packed[o:o + nr * lb].reshape(nr, lb).contiguous(); o += nr * lb
    row_request_indices = torch.tensor(
        msg["row_request_indices"], dtype=torch.int64
    )

    import time
    t0 = time.perf_counter()
    plan = dict(ext.lru_plan_installs_from_compact_cpu(
        request_ids,
        layer_name,
        group_idx,
        row_request_indices,          # CPU int64
        context_lens,                 # CPU int64
        remote_page_ids,              # CPU int64
        remote_page_table,            # CPU int64
        remote_page_counts,           # CPU int64
        local_page_ids,               # CPU int64
        local_page_counts,            # CPU int64
        int(msg["fallback_access_step"]),
        False,                        # include_details: decode records metrics
    ))

    request_indices = plan["request_indices"]
    target_block_ids = plan["target_block_ids"]
    staging_indices = plan["staging_indices"]
    total_installs = int(target_block_ids.numel())

    # Commit on the worker's authoritative book. Success mask = all-1: decode
    # performs the copy but no longer commits (Plan B: bookless decode); the
    # worker owns g_lru_states and publishes the resulting deviation to decode.
    request_success = torch.ones(
        int(request_indices.numel()), dtype=torch.int64
    )
    from vllm.v1.attention.backends.lserve_tma_fetch import lru_commit_installs_cpu
    lru_commit_installs_cpu(
        request_ids=request_ids,
        layer_name=layer_name,
        group_idx=group_idx,
        plan=plan,
        request_success_mask=request_success,
    )
    plan_compute_us = (time.perf_counter() - t0) * 1e6

    # Defer the post-commit deviation publish until AFTER we've sent the plan
    # response back to decode -- the publish re-runs get_block_rows and must not
    # add to decode's blocking collect_plan wait. The main loop drains this.
    state.post_plan_publish = (layer_name, group_idx)

    # Ship back ONLY what decode needs (Plan B): the copy uses target_block_ids +
    # staging_indices; everything else in the ~17-tensor plan dict (request_*,
    # counts, selected/miss/fallback details/offsets) was only for the old decode
    # commit -- now dead weight that would be pickled+piped every plan. Trimming
    # to 2 tensors + scalars cuts the collect_plan transfer cost. plan_compute_us
    # is the pure planning+commit time so the metrics file can separate compute
    # from transfer.
    return {
        "type": "plan",
        # Return PLAIN PYTHON LISTS, not torch tensors. Pickling a torch CPU
        # tensor over a multiprocessing pipe triggers torch's reduction, which
        # relocates the tensor storage into a fresh /dev/shm segment (fd passing
        # + mmap on both ends) *per tensor per plan* -- ~425µs regardless of the
        # (tiny) element count, and the real driver of collect_recv_us. Decode
        # only ever consumes these via .tolist() anyway, so ship lists directly.
        "target_block_ids": target_block_ids.tolist(),
        "staging_indices": staging_indices.tolist(),
        "total_installs": total_installs,
        "plan_compute_us": plan_compute_us,
        # Previous plan's post-plan get_block_rows re-run time (this plan's isn't
        # known until after we send). Aggregated over the run it shows whether the
        # re-run is what backs up collect_plan.
        "postplan_us": state.last_postplan_us,
    }


def _drain_post_plan_publish(state: _WorkerState) -> None:
    """Publish post-commit deviations for the just-planned (layer, group).

    Runs AFTER the plan response was sent, so re-running get_block_rows here is
    off decode's blocking collect_plan path. Gives decode the install at its next
    block-table build (1-step latency, matching inline/thread).
    """
    key = state.post_plan_publish
    state.post_plan_publish = None
    if key is None or state.publish is None:
        return
    seed_msg = state.last_seed.get(key)
    if seed_msg is None:
        return
    import time
    t0 = time.perf_counter()
    try:
        _get_block_rows_and_publish(state, seed_msg)
    except BaseException:  # noqa: BLE001 - publish is best-effort
        logger.warning(
            "LServe LRU worker: post-plan deviation publish failed.",
            exc_info=True,
        )
    state.last_postplan_us = (time.perf_counter() - t0) * 1e6


def _run_clear(state: _WorkerState, request_id: str | None) -> None:
    """Clear the mirror book for one request (ordered behind seeds/plans)."""
    from vllm.v1.attention.backends.lserve_tma_fetch import lru_clear_cpu

    try:
        lru_clear_cpu(request_id)
        # Drop published-deviation bookkeeping for this request so a later
        # request that reuses the id starts from a clean slate (and re-publishes
        # instead of being suppressed by a stale last_published entry).
        if request_id is None:
            state.last_published.clear()
        else:
            for key in [k for k in state.last_published if k[0] == request_id]:
                state.last_published.pop(key, None)
    except BaseException as exc:  # noqa: BLE001
        logger.exception("LServe LRU clear failed in worker.")
        if state.pending_error is None:
            state.pending_error = f"{exc!r}\n{traceback.format_exc()}"


def run_lru_install_worker_main(
    conn: Connection, publish_conn: Connection | None = None
) -> None:
    """Blocking command loop for the CPU-only LRU planning worker.

    Commands: ``init`` / ``seed`` (fire-and-forget book sync) / ``plan`` (blocking,
    returns the install plan) / ``clear`` / ``drain`` / ``shutdown``. ``publish_conn``
    (if provided) is the send end of a one-way FIFO pipe on which the worker pushes
    logical_to_block deviations for decode to overlay.
    """
    state = _WorkerState()
    state.publish = publish_conn
    try:
        init_msg = conn.recv()
        if init_msg.get("cmd") != "init":
            raise RuntimeError(
                "LServe LRU install worker expected initial 'init' command, got "
                f"{init_msg!r}."
            )
        conn.send(_run_init(state, init_msg["payload"]))

        while True:
            msg = conn.recv()
            cmd = msg.get("cmd")
            if cmd == "seed":
                _run_seed(state, msg)  # fire-and-forget
            elif cmd == "plan":
                if state.pending_error is not None:
                    err = state.pending_error
                    state.pending_error = None
                    conn.send({"type": "error", "error": err})
                else:
                    conn.send(_run_plan(state, msg))
                    _drain_post_plan_publish(state)
            elif cmd == "clear":
                _run_clear(state, msg.get("request_id"))  # fire-and-forget
            elif cmd == "drain":
                if state.pending_error is not None:
                    err = state.pending_error
                    state.pending_error = None
                    conn.send({"type": "error", "error": err})
                else:
                    conn.send({"type": "ack", "cmd": "drain"})
            elif cmd == "shutdown":
                conn.send({"type": "ack", "cmd": cmd})
                return
            else:
                raise RuntimeError(
                    f"Unknown LServe LRU install worker command: {cmd!r}"
                )
    except BaseException as exc:
        try:
            conn.send({
                "type": "error",
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            })
        except Exception:
            pass
        raise
    finally:
        # Detach (do NOT unlink — the parent created it) the request shm.
        if state.req_shm is not None:
            try:
                state.req_view = None
                state.req_shm.close()
            except Exception:
                pass
        if state.publish is not None:
            try:
                state.publish.close()
            except Exception:
                pass
            state.publish = None


# ---------------------------------------------------------------------------
# Parent-process client
# ---------------------------------------------------------------------------
class LruInstallProcessWorker:
    """Parent-side client for the CPU-only LRU planning worker process."""

    def __init__(self) -> None:
        self._proc: Any = None
        self._conn: Connection | None = None
        self._started = False
        self._failed = False
        self._plan_inflight = False
        self._lock = threading.Lock()
        self._req_shm: Any = None      # SharedMemory (decode -> worker)
        self._req_view: Any = None     # numpy int64 view over _req_shm
        self._req_cap: int = 0         # capacity in int64 elements
        self._publish_conn: Connection | None = None  # recv end (worker -> decode)
        # -- _recv instrumentation (last call) ------------------------------
        # Split the collect_plan wait into "poll" (blocking wait for the worker
        # to have data ready) vs "recv" (pickle/transport). Compare poll vs the
        # worker's plan_compute_us to see how much of the ~1ms is round-trip /
        # wakeup / queue wait rather than actual planning.
        self._last_poll_us: float = 0.0
        self._last_recv_us: float = 0.0
        self._last_ready_immediately: bool = False

    @property
    def is_started(self) -> bool:
        return self._started

    @property
    def is_failed(self) -> bool:
        return self._failed

    def ensure_started(self, cpu_core: int) -> bool:
        """Spawn the worker once and complete the init handshake."""
        with self._lock:
            if self._started:
                return True
            if self._failed:
                return False
            try:
                import multiprocessing as mp

                # Create the request shared-memory buffer (best-effort). If it
                # fails, plan requests fall back to sending the tensor on the pipe.
                req_shm_name = None
                try:
                    import numpy as np
                    from multiprocessing import shared_memory

                    self._req_shm = shared_memory.SharedMemory(
                        create=True, size=_LRU_REQ_SHM_BYTES
                    )
                    self._req_cap = self._req_shm.size // 8  # int64 elements
                    self._req_view = np.ndarray(
                        (self._req_cap,), dtype=np.int64, buffer=self._req_shm.buf
                    )
                    req_shm_name = self._req_shm.name
                except Exception:
                    logger.warning(
                        "LServe LRU install worker: failed to create request "
                        "shm; plan requests will use the pipe.",
                        exc_info=True,
                    )
                    self._req_shm = None
                    self._req_view = None

                ctx = mp.get_context("spawn")
                parent_conn, child_conn = ctx.Pipe()
                # One-way FIFO publish pipe (worker -> decode) for deviation maps.
                publish_recv, publish_send = ctx.Pipe(duplex=False)
                proc = ctx.Process(
                    target=run_lru_install_worker_main,
                    args=(child_conn, publish_send),
                    name="lserve-lru-install-worker",
                )
                proc.daemon = True
                proc.start()
                child_conn.close()
                publish_send.close()  # child holds the send end now
                self._proc = proc
                self._conn = parent_conn
                self._publish_conn = publish_recv
                parent_conn.send({
                    "cmd": "init",
                    "payload": {"cpu_core": cpu_core, "req_shm_name": req_shm_name},
                })
                ready = self._recv(
                    _lserve_lru_install_ipc_timeout_s(), expected="ready"
                )
                self._started = True
                # If the worker couldn't attach the shm, disable it on our side
                # too so plan requests consistently fall back to the pipe (avoids
                # a mismatch where we strip the packed tensor but the worker can't
                # read shm).
                if not ready.get("shm_ok") and self._req_shm is not None:
                    self._req_view = None
                    try:
                        self._req_shm.close()
                        self._req_shm.unlink()
                    except Exception:
                        pass
                    self._req_shm = None
                    self._req_cap = 0
                logger.info(
                    "LServe LRU install (CPU planning) worker started "
                    "(pid=%s, req_shm=%s).",
                    proc.pid,
                    req_shm_name if self._req_view is not None else None,
                )
                return True
            except BaseException:
                logger.warning(
                    "LServe LRU install worker failed to start; falling back to "
                    "thread/inline install.",
                    exc_info=True,
                )
                self._failed = True
                self._teardown_proc()
                return False

    def submit_seed(self, seed_msg: dict[str, Any]) -> None:
        """Fire-and-forget a book-sync seed (get_block_rows inputs)."""
        conn = self._conn
        if not self._started or self._failed or conn is None:
            return
        try:
            seed_msg["cmd"] = "seed"
            conn.send(seed_msg)
        except BaseException:
            logger.warning("LServe LRU seed submit failed.", exc_info=True)
            self._failed = True

    def drain_published(self) -> list[tuple]:
        """Return all deviation-map updates the worker has published so far.

        Non-blocking: drains whatever is currently in the FIFO publish pipe and
        returns it in order as ``(request_id, layer_name, group_idx, dev)`` tuples
        where ``dev`` is a ``{logical_page: block_id}`` dict (empty dict == clear).
        Decode applies these in order to keep its overlay map in lockstep with the
        worker's book. Never raises -- a broken pipe just yields no updates.
        """
        conn = self._publish_conn
        if conn is None or self._failed:
            return []
        out: list[tuple] = []
        try:
            while conn.poll():
                out.append(conn.recv())
        except (EOFError, OSError):
            # Worker gone / pipe closed: stop reading, let the control path
            # surface the failure. Don't disable here (drain is best-effort).
            pass
        except BaseException:
            logger.warning(
                "LServe LRU: draining published deviation maps failed.",
                exc_info=True,
            )
        return out

    def request_plan(self, plan_msg: dict[str, Any]) -> dict | None:
        """Send a plan request and block for the plan. Returns None on failure."""
        conn = self._conn
        if not self._started or self._failed or conn is None:
            return None
        try:
            plan_msg["cmd"] = "plan"
            conn.send(plan_msg)
            return self._recv(
                _lserve_lru_install_ipc_timeout_s(), expected="plan"
            )
        except BaseException:
            logger.warning(
                "LServe LRU plan request failed; disabling process worker.",
                exc_info=True,
            )
            self._failed = True
            return None

    def send_plan_request(self, plan_msg: dict[str, Any]) -> bool:
        """Fire-and-forget a plan request (async). Collect later with collect_plan.

        Only one plan may be in flight at a time (single-buffer pipeline). The big
        packed int64 buffer is written into shared memory (not pickled): the pipe
        message then carries only a small header + strings and doubles as the
        "data ready" signal. Falls back to sending the tensor on the pipe if shm
        is unavailable or too small.
        """
        conn = self._conn
        if not self._started or self._failed or conn is None:
            return False
        try:
            packed = plan_msg.get("packed")
            if (
                self._req_view is not None
                and packed is not None
                and int(packed.numel()) <= self._req_cap
            ):
                n = int(packed.numel())
                # memcpy the packed buffer into shared memory (no pickle).
                self._req_view[:n] = packed.numpy()
                plan_msg = dict(plan_msg)          # shallow copy; drop the tensor
                plan_msg.pop("packed", None)
                plan_msg["use_shm"] = True
                plan_msg["req_len"] = n
            plan_msg["cmd"] = "plan"
            conn.send(plan_msg)
            self._plan_inflight = True
            return True
        except BaseException:
            logger.warning(
                "LServe LRU plan send failed; disabling process worker.",
                exc_info=True,
            )
            self._failed = True
            return False

    def collect_plan(self) -> dict | None:
        """Block for the in-flight plan (usually already done -> instant)."""
        conn = self._conn
        if not self._plan_inflight or self._failed or conn is None:
            self._plan_inflight = False
            return None
        try:
            resp = self._recv(
                _lserve_lru_install_ipc_timeout_s(), expected="plan"
            )
            self._plan_inflight = False
            if isinstance(resp, dict):
                # Attach the split _recv timing so the metrics jsonl can compare
                # the collect_plan wait (poll vs recv) against plan_compute_us.
                resp["collect_poll_us"] = self._last_poll_us
                resp["collect_recv_us"] = self._last_recv_us
                resp["collect_ready_immediately"] = self._last_ready_immediately
            return resp
        except BaseException:
            logger.warning(
                "LServe LRU plan collect failed; disabling process worker.",
                exc_info=True,
            )
            self._failed = True
            self._plan_inflight = False
            return None

    def submit_lru_clear(self, request_id: str | None) -> None:
        """Fire-and-forget a request-teardown clear (ordered behind installs)."""
        conn = self._conn
        if not self._started or self._failed or conn is None:
            return
        try:
            conn.send({"cmd": "clear", "request_id": request_id})
        except BaseException:
            logger.warning("LServe LRU clear submit failed.", exc_info=True)
            self._failed = True

    def drain(self) -> None:
        """Barrier: ensure all queued seeds/clears are processed."""
        conn = self._conn
        if not self._started or self._failed or conn is None:
            return
        try:
            conn.send({"cmd": "drain"})
            self._recv(_lserve_lru_install_ipc_timeout_s(), expected="ack")
        except BaseException:
            logger.warning(
                "LServe LRU install worker drain failed; disabling process "
                "worker for the rest of this run.",
                exc_info=True,
            )
            self._failed = True

    def shutdown(self) -> None:
        with self._lock:
            conn = self._conn
            if self._started and conn is not None:
                try:
                    conn.send({"cmd": "shutdown"})
                    self._recv(_lserve_lru_install_ipc_timeout_s(), expected="ack")
                except BaseException:
                    pass
            self._teardown_proc()
            self._started = False

    # -- internals ----------------------------------------------------------
    def _teardown_proc(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None
        if self._publish_conn is not None:
            try:
                self._publish_conn.close()
            except Exception:
                pass
            self._publish_conn = None
        if self._proc is not None:
            try:
                self._proc.join(timeout=5)
            except Exception:
                pass
            self._proc = None
        # Release the request shared-memory buffer (this process created it).
        self._req_view = None
        if self._req_shm is not None:
            try:
                self._req_shm.close()
                self._req_shm.unlink()
            except Exception:
                pass
            self._req_shm = None
            self._req_cap = 0

    def _recv(self, timeout_s: float, *, expected: str | None = None) -> dict:
        conn = self._conn
        if conn is None:
            raise RuntimeError("LServe LRU install worker connection is closed.")
        proc = self._proc
        # Probe: was the response already sitting in the pipe when we got here?
        # True  => the worker finished before decode reached collect_plan (the
        #          wait happened elsewhere / overlap fully hid it).
        # False => we are genuinely blocking on the worker + cross-process wakeup.
        self._last_ready_immediately = conn.poll(0)
        t0 = time.perf_counter()
        ready = conn.poll(timeout_s)
        t1 = time.perf_counter()
        self._last_poll_us = (t1 - t0) * 1e6
        if not ready:
            self._last_recv_us = 0.0
            if proc is not None and not proc.is_alive():
                raise RuntimeError(
                    "LServe LRU install worker exited unexpectedly "
                    f"(exitcode={proc.exitcode})."
                )
            raise RuntimeError(
                "Timed out waiting for LServe LRU install worker "
                f"(expected={expected!r}, timeout={timeout_s}s)."
            )
        resp = conn.recv()
        self._last_recv_us = (time.perf_counter() - t1) * 1e6
        if resp.get("type") == "error":
            raise RuntimeError(
                "LServe LRU install worker failed: "
                f"{resp.get('error')}\n{resp.get('traceback', '')}"
            )
        if expected is not None and resp.get("type") != expected:
            raise RuntimeError(
                "Unexpected LServe LRU install worker response: "
                f"expected={expected!r}, got={resp!r}."
            )
        return resp


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------
_LRU_INSTALL_PROCESS_WORKER: LruInstallProcessWorker | None = None
_LRU_INSTALL_PROCESS_WORKER_LOCK = threading.Lock()


def get_lru_install_process_worker() -> LruInstallProcessWorker:
    """Return the process-wide CPU LRU planning worker client."""
    global _LRU_INSTALL_PROCESS_WORKER
    if _LRU_INSTALL_PROCESS_WORKER is None:
        with _LRU_INSTALL_PROCESS_WORKER_LOCK:
            if _LRU_INSTALL_PROCESS_WORKER is None:
                _LRU_INSTALL_PROCESS_WORKER = LruInstallProcessWorker()
    return _LRU_INSTALL_PROCESS_WORKER


def has_lru_install_process_worker() -> bool:
    return (
        _LRU_INSTALL_PROCESS_WORKER is not None
        and _LRU_INSTALL_PROCESS_WORKER.is_started
        and not _LRU_INSTALL_PROCESS_WORKER.is_failed
    )


def drain_lru_install_process_worker() -> None:
    """Join any pending seeds/clears (before staging reuse / teardown)."""
    if (
        _LRU_INSTALL_PROCESS_WORKER is not None
        and _LRU_INSTALL_PROCESS_WORKER.is_started
        and not _LRU_INSTALL_PROCESS_WORKER.is_failed
    ):
        _LRU_INSTALL_PROCESS_WORKER.drain()
