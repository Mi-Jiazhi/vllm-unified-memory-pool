# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validated archive descriptions and CPU-only producer page provenance."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, fields
from math import lcm
from typing import Any

UKV_ARCHIVE_OFFER = b"UKV_ARCHIVE_OFFER:"
UKV_ARCHIVE_ACCEPT = b"UKV_ARCHIVE_ACCEPT:"
UKV_ARCHIVE_REJECT = b"UKV_ARCHIVE_REJECT:"
UKV_ARCHIVE_DONE = b"UKV_ARCHIVE_DONE:"
UKV_ARCHIVE_ACK = b"UKV_ARCHIVE_ACK:"
UKV_ARCHIVE_CANCEL = b"UKV_ARCHIVE_CANCEL:"
UKV_ARCHIVE_DRAINED = b"UKV_ARCHIVE_DRAINED:"

NON_RESIDENT = -1


def _require_int(value: Any, name: str, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _require_name(value: Any, name: str) -> None:
    if type(value) is not str or not value:
        raise ValueError(f"{name} must be a non-empty string")


def _validate_block_ids(block_ids: Any) -> None:
    if type(block_ids) is not tuple:
        raise ValueError("block ids must be a tuple")
    for block_id in block_ids:
        _require_int(block_id, "block_id", NON_RESIDENT)


@dataclass(frozen=True)
class ArchivePage:
    layer_name: str
    logical_page: int
    source: str
    block_id: int

    def validate(self) -> None:
        _require_name(self.layer_name, "layer_name")
        _require_int(self.logical_page, "logical_page")
        if type(self.source) is not str or self.source not in ("decode", "producer"):
            raise ValueError("source must be 'decode' or 'producer'")
        _require_int(self.block_id, "block_id", 1)


@dataclass(frozen=True)
class ArchiveGroupSpec:
    group_id: int
    layer_names: tuple[str, ...]
    block_size: int
    sliding_window: int | None = None

    def validate(self) -> None:
        _require_int(self.group_id, "group_id")
        _require_int(self.block_size, "block_size", 1)
        if self.sliding_window is not None:
            _require_int(self.sliding_window, "sliding_window", 1)
        if type(self.layer_names) is not tuple or not self.layer_names:
            raise ValueError("layer_names must be a non-empty tuple")
        for layer_name in self.layer_names:
            _require_name(layer_name, "layer_name")
        if len(set(self.layer_names)) != len(self.layer_names):
            raise ValueError("layer_names must be unique")


@dataclass(frozen=True)
class ArchivePlan:
    archive_id: str
    producer_request_id: str
    consumer_request_id: str
    prefill_request_id: int
    request_generation: int
    consumer_generation: int
    handoff_epoch: int
    producer_engine_id: str
    consumer_engine_id: str
    tp_size: int
    tp_rank: int
    num_tokens: int
    num_prompt_tokens: int
    token_ids: tuple[int, ...]
    block_hashes: tuple[bytes, ...]
    hash_block_size: int
    hash_fingerprint: str
    pages: tuple[ArchivePage, ...]
    # "archive" copies a generated-token prefix into fresh producer blocks;
    # "restore" copies displaced prompt pages back into their home blocks and
    # carries no hashes (the producer keys its own request). A restore that
    # also exports a generated prefix sets ``num_tokens`` to that boundary and
    # ``token_ids`` to the tokens past the prompt; the producer hashes them.
    kind: str = "archive"
    # Layers sharing one block table whose pages are listed once, under the
    # first layer of the group.
    group_layers: tuple[tuple[str, ...], ...] = ()
    # Pipeline stage of the worker pair this plan moves pages between. Each
    # stage plans only its own layers; the rank among all of the engine's
    # workers is pp_rank * tp_size + tp_rank.
    pp_rank: int = 0

    @property
    def worker_rank(self) -> int:
        return self.pp_rank * self.tp_size + self.tp_rank

    def representatives(
        self, local_layers: Collection[str] | None = None
    ) -> dict[str, str]:
        """The layer each grouped layer's pages are listed under.

        Under pipeline parallelism a group's first layer can sit on another
        stage, so each stage lists a group under its first local layer.
        """
        result: dict[str, str] = {}
        for group in self.group_layers:
            members = [
                layer
                for layer in group
                if local_layers is None or layer in local_layers
            ]
            result.update(dict.fromkeys(members, members[0] if members else ""))
        return result

    def to_wire(self) -> dict[str, Any]:
        self.validate()
        payload = {field.name: getattr(self, field.name) for field in fields(self)}
        payload["token_ids"] = list(self.token_ids)
        payload["block_hashes"] = list(self.block_hashes)
        payload["group_layers"] = [list(group) for group in self.group_layers]
        payload["pages"] = [
            {
                "layer_name": page.layer_name,
                "logical_page": page.logical_page,
                "source": page.source,
                "block_id": page.block_id,
            }
            for page in self.pages
        ]
        return payload

    @classmethod
    def from_wire(cls, payload: dict[str, Any]) -> ArchivePlan:
        if type(payload) is not dict or payload.keys() != _PLAN_FIELDS:
            raise ValueError("invalid archive plan fields")
        for name in ("token_ids", "block_hashes", "pages", "group_layers"):
            if type(payload[name]) not in (list, tuple):
                raise ValueError(f"{name} must be an array")
        if any(type(group) not in (list, tuple) for group in payload["group_layers"]):
            raise ValueError("group_layers must contain arrays")
        pages = []
        for page in payload["pages"]:
            if type(page) is not dict or page.keys() != _PAGE_FIELDS:
                raise ValueError("invalid archive page fields")
            pages.append(
                ArchivePage(
                    page["layer_name"],
                    page["logical_page"],
                    page["source"],
                    page["block_id"],
                )
            )
        plan = cls(
            **{
                **payload,
                "token_ids": tuple(payload["token_ids"]),
                "block_hashes": tuple(payload["block_hashes"]),
                "group_layers": tuple(tuple(g) for g in payload["group_layers"]),
                "pages": tuple(pages),
            }
        )
        plan.validate()
        return plan

    def validate(self) -> None:
        for name in (
            "archive_id",
            "producer_request_id",
            "consumer_request_id",
            "producer_engine_id",
            "consumer_engine_id",
            "hash_fingerprint",
        ):
            _require_name(getattr(self, name), name)
        for name in ("prefill_request_id", "tp_size", "num_tokens", "hash_block_size"):
            _require_int(getattr(self, name), name, 1)
        for name in (
            "request_generation",
            "consumer_generation",
            "handoff_epoch",
            "tp_rank",
            "num_prompt_tokens",
            "pp_rank",
        ):
            _require_int(getattr(self, name), name)
        if self.tp_rank >= self.tp_size:
            raise ValueError("tp_rank must be less than tp_size")
        if self.num_prompt_tokens > self.num_tokens:
            raise ValueError("num_prompt_tokens must not exceed num_tokens")
        if self.kind == "restore":
            if type(self.pages) is not tuple:
                raise ValueError("pages must be a tuple")
            if (
                type(self.token_ids) is not tuple
                or len(self.token_ids) != self.num_tokens - self.num_prompt_tokens
            ):
                raise ValueError("restore token_ids must be the tokens past the prompt")
            for token_id in self.token_ids:
                _require_int(token_id, "token_id")
            if self.block_hashes != ():
                raise ValueError("restore plans carry no hashes")
        elif self.kind == "archive":
            self._validate_tokens()
            if not self.pages:
                raise ValueError("pages must be a non-empty tuple")
        else:
            raise ValueError("kind must be 'archive' or 'restore'")
        if type(self.group_layers) is not tuple:
            raise ValueError("group_layers must be a tuple")
        grouped: set[str] = set()
        for group in self.group_layers:
            if type(group) is not tuple or not group:
                raise ValueError("group_layers must contain non-empty tuples")
            for layer_name in group:
                _require_name(layer_name, "layer_name")
                if layer_name in grouped:
                    raise ValueError("a layer may be in one layer group")
                grouped.add(layer_name)
        seen = set()
        for page in self.pages:
            if type(page) is not ArchivePage:
                raise ValueError("pages must contain ArchivePage values")
            page.validate()
            identity = (page.layer_name, page.logical_page)
            if identity in seen:
                raise ValueError("duplicate archive layer/page")
            seen.add(identity)

    def _validate_tokens(self) -> None:
        if self.num_tokens % self.hash_block_size:
            raise ValueError("num_tokens must align to hash_block_size")
        if type(self.token_ids) is not tuple or len(self.token_ids) != self.num_tokens:
            raise ValueError("token_ids length must equal num_tokens")
        for token_id in self.token_ids:
            _require_int(token_id, "token_id")
        if (
            type(self.block_hashes) is not tuple
            or len(self.block_hashes) != self.num_tokens // self.hash_block_size
        ):
            raise ValueError("block_hashes length must match the archive boundary")
        if any(type(value) is not bytes or not value for value in self.block_hashes):
            raise ValueError("block_hashes must contain non-empty bytes")
        if type(self.pages) is not tuple:
            raise ValueError("pages must be a tuple")


_PLAN_FIELDS = frozenset(field.name for field in fields(ArchivePlan))
_PAGE_FIELDS = frozenset(field.name for field in fields(ArchivePage))


def plan_archive_pages(
    *,
    groups: tuple[ArchiveGroupSpec, ...],
    decode_block_ids_by_group: tuple[tuple[int, ...], ...],
    producer_block_ids_by_layer: dict[str, tuple[int, ...]],
    computed_tokens: int,
    hash_tokens: int,
    scheduler_block_size: int = 1,
    use_eagle: bool = False,
    min_tokens: int = 0,
    producer_computed_tokens: int | None = None,
    diagnostics: dict[str, Any] | None = None,
) -> tuple[int, tuple[ArchivePage, ...]]:
    """Find the largest jointly aligned boundary with every required KV page.

    Block sizes are original token widths, not compressed storage widths.
    Producer pages require an explicit computed-token cap: an allocated prompt
    tail is not necessarily a complete block. The caller includes hash alignment
    in ``scheduler_block_size`` and excludes the last uncomputed sampled token.
    EAGLE sliding-window pages include the extra block inspected by cache lookup;
    the caller must also provide that block's hash when installing the archive.
    """
    for name, value in (
        ("computed_tokens", computed_tokens),
        ("hash_tokens", hash_tokens),
        ("min_tokens", min_tokens),
    ):
        _require_int(value, name)
    _require_int(scheduler_block_size, "scheduler_block_size", 1)
    if type(use_eagle) is not bool:
        raise ValueError("use_eagle must be a bool")
    if producer_computed_tokens is not None:
        _require_int(producer_computed_tokens, "producer_computed_tokens")
    if type(groups) is not tuple or type(decode_block_ids_by_group) is not tuple:
        raise ValueError("groups and decode rows must be tuples")
    if type(producer_block_ids_by_layer) is not dict:
        raise ValueError("producer rows must be a dict")
    for row in decode_block_ids_by_group:
        _validate_block_ids(row)

    group_ids: set[int] = set()
    layer_names: set[str] = set()
    alignment = scheduler_block_size
    required_tails: dict[int, int] = {}
    for group in groups:
        if type(group) is not ArchiveGroupSpec:
            raise ValueError("groups must contain ArchiveGroupSpec values")
        group.validate()
        if group.group_id in group_ids:
            raise ValueError("duplicate group_id")
        if group.group_id >= len(decode_block_ids_by_group):
            raise ValueError("group_id has no decode row")
        if layer_names.intersection(group.layer_names):
            raise ValueError("layer_names must be unique across groups")
        group_ids.add(group.group_id)
        layer_names.update(group.layer_names)
        alignment = lcm(alignment, group.block_size)
        if group.sliding_window is not None:
            from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager

            # Even a size-one window needs one hash lookup to establish a hit.
            required_tails[group.group_id] = max(
                1,
                SlidingWindowManager._contiguous_blocks_for_hit(
                    group.sliding_window, group.block_size, use_eagle
                ),
            )
    for layer_name, row in producer_block_ids_by_layer.items():
        _require_name(layer_name, "producer layer_name")
        if layer_name not in layer_names:
            raise ValueError("producer layer has no archive group")
        _validate_block_ids(row)
    if not groups:
        return 0, ()

    limit = min(computed_tokens, hash_tokens)
    producer_limit = producer_computed_tokens or 0
    for boundary in range(limit // alignment * alignment, min_tokens, -alignment):
        pages: list[ArchivePage] = []
        complete = True
        for group in groups:
            end = boundary // group.block_size
            start = 0
            if group.sliding_window is not None:
                end += int(use_eagle)
                start = max(0, end - required_tails[group.group_id])
                if end * group.block_size > limit:
                    complete = False
                    break
            decode_row = decode_block_ids_by_group[group.group_id]
            for layer_name in group.layer_names:
                producer_row = producer_block_ids_by_layer.get(layer_name, ())
                for logical_page in range(start, end):
                    if logical_page < len(decode_row) and decode_row[logical_page] > 0:
                        source, block_id = "decode", decode_row[logical_page]
                    elif (
                        logical_page < len(producer_row)
                        and producer_row[logical_page] > 0
                        and (logical_page + 1) * group.block_size <= producer_limit
                    ):
                        source, block_id = "producer", producer_row[logical_page]
                    else:
                        if diagnostics is not None:
                            diagnostics.setdefault(
                                "first_gap",
                                {
                                    "boundary": boundary,
                                    "layer": layer_name,
                                    "group": group.group_id,
                                    "page": logical_page,
                                    "block_size": group.block_size,
                                    "decode_block": decode_row[logical_page]
                                    if logical_page < len(decode_row)
                                    else None,
                                    "producer_block": producer_row[logical_page]
                                    if logical_page < len(producer_row)
                                    else None,
                                    "producer_limit": producer_limit,
                                },
                            )
                        complete = False
                        break
                    pages.append(
                        ArchivePage(layer_name, logical_page, source, block_id)
                    )
                if not complete:
                    break
            if not complete:
                break
        if complete:
            return boundary, tuple(pages)
    return 0, ()


class ArchiveSourceMirror:
    """Track producer locations from published swaps, never infer missing events.

    The directory may lead the producer until its writeback completes. Callers
    must join publication and drain producer completions before using a
    snapshot as an archive source, and invalidate it if a descriptor or
    lifecycle event is lost. One sequence may cover several disjoint swaps.
    """

    def __init__(
        self,
        *,
        request_generation: int,
        handoff_epoch: int,
        producer_pages_by_layer: dict[str, tuple[int, ...]],
        conserve_pool: bool,
    ) -> None:
        self.request_generation = request_generation
        self.handoff_epoch = handoff_epoch
        self.conserve_pool = conserve_pool
        self.valid = True
        self.invalid_reason: str | None = None
        self._pages: dict[str, list[int]] = {}
        self._warm_done: set[tuple[str, int]] = set()
        self._completed: set[tuple[str, int, int, int]] = set()
        self._page_sequences: dict[tuple[str, int], int] = {}
        try:
            _require_int(request_generation, "request_generation")
            _require_int(handoff_epoch, "handoff_epoch")
            if type(conserve_pool) is not bool:
                raise ValueError("conserve_pool must be a bool")
            if type(producer_pages_by_layer) is not dict:
                raise ValueError("producer pages must be a dict")
            for layer_name, row in producer_pages_by_layer.items():
                _require_name(layer_name, "layer_name")
                _validate_block_ids(row)
                positive_ids = [block_id for block_id in row if block_id > 0]
                if len(set(positive_ids)) != len(positive_ids):
                    raise ValueError("producer pages alias within a layer")
                self._pages[layer_name] = list(row)
        except ValueError as error:
            self.invalidate(f"initial_directory: {error}")

    def invalidate(self, reason: str) -> None:
        if self.valid:
            self.invalid_reason = reason
        self.valid = False

    def mark_decode_owned(
        self,
        layer_name: str,
        pages: tuple[int, ...],
        *,
        request_generation: int,
        handoff_epoch: int,
    ) -> None:
        if not self.valid:
            return
        if (
            type(request_generation) is not int
            or request_generation != self.request_generation
            or type(handoff_epoch) is not int
            or handoff_epoch != self.handoff_epoch
            or type(layer_name) is not str
            or layer_name not in self._pages
            or type(pages) is not tuple
        ):
            self.invalidate(f"warm_identity: layer={layer_name!r}")
            return
        row = self._pages[layer_name]
        for page in pages:
            if type(page) is not int or not 0 <= page < len(row):
                self.invalidate(f"warm_page_range: layer={layer_name} page={page}")
                return
            key = (layer_name, page)
            if key not in self._warm_done and key in self._page_sequences:
                self.invalidate(
                    f"warm_owner: layer={layer_name} page={page} block={row[page]}"
                )
                return
        for page in pages:
            key = (layer_name, page)
            if key not in self._warm_done:
                # A clipped window may already have no producer source. Keep
                # that hole null: it must not become a valid swap victim.
                if row[page] != 0:
                    row[page] = NON_RESIDENT
                self._warm_done.add(key)

    def complete_swap(
        self,
        layer_name: str,
        incoming_page: int,
        victim_page: int,
        sequence: int,
        *,
        request_generation: int,
    ) -> None:
        if not self.valid:
            return
        if (
            type(request_generation) is not int
            or request_generation != self.request_generation
            or type(layer_name) is not str
            or layer_name not in self._pages
            or type(sequence) is not int
            or sequence < 0
            or type(incoming_page) is not int
            or type(victim_page) is not int
            or incoming_page == victim_page
        ):
            self.invalidate(f"swap_identity: layer={layer_name!r} seq={sequence}")
            return
        row = self._pages[layer_name]
        if not (0 <= incoming_page < len(row) and 0 <= victim_page < len(row)):
            self.invalidate(
                f"swap_page_range: layer={layer_name} incoming={incoming_page} "
                f"victim={victim_page} pages={len(row)}"
            )
            return
        if not self.conserve_pool:
            return
        event = (layer_name, sequence, incoming_page, victim_page)
        if event in self._completed:
            return
        keys = ((layer_name, incoming_page), (layer_name, victim_page))
        if (
            row[incoming_page] <= 0
            or row[victim_page] != NON_RESIDENT
            or any(sequence <= self._page_sequences.get(key, -1) for key in keys)
        ):
            previous = tuple(self._page_sequences.get(key, -1) for key in keys)
            self.invalidate(
                f"swap_owner: layer={layer_name} incoming={incoming_page} "
                f"victim={victim_page} blocks={row[incoming_page]},{row[victim_page]} "
                f"seq={sequence} previous={previous}"
            )
            return
        row[victim_page] = row[incoming_page]
        row[incoming_page] = NON_RESIDENT
        for key in keys:
            self._page_sequences[key] = sequence
        self._completed.add(event)

    def snapshot(self) -> dict[str, tuple[int, ...]]:
        if not self.valid:
            return {}
        return {layer_name: tuple(row) for layer_name, row in self._pages.items()}
