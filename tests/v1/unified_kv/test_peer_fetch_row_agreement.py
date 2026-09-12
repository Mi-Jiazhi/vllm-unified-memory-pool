# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""The one-representative-row-list precondition of a peer-fetch install.

Without conservation the producer installs a single group's block rows and the
copy engine replays them for every peer-fetch layer at that layer's own slot
offset. Nothing else checks that the layers actually agree, and a violation is
silent: the consumer still gets well-formed KV, just from the wrong blocks.
"""

from types import SimpleNamespace

import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.nixl.peer_fetch_negotiation import (
    PeerFetchNegotiator,
)

pytestmark = pytest.mark.cpu_test

CSA_GROUPS = (1, 2, 3)
ROWS = [11, 12, 13, 14]


def _negotiator(monkeypatch):
    """A negotiator whose only live parts are the group table and the layout."""
    groups = [
        SimpleNamespace(layer_names=(f"layer{gid}",))
        for gid in range(1 + max(CSA_GROUPS))
    ]
    worker = SimpleNamespace(kv_cache_config=SimpleNamespace(kv_cache_groups=groups))
    negotiator = PeerFetchNegotiator.__new__(PeerFetchNegotiator)
    negotiator._worker = worker
    negotiator._conserve_pool = False
    layout = SimpleNamespace(
        layer_index_by_name={
            f"layer{gid}": index for index, gid in enumerate(CSA_GROUPS)
        }
    )
    monkeypatch.setattr(
        PeerFetchNegotiator, "packed_layout", lambda self: layout, raising=False
    )
    return negotiator


def test_agreeing_layers_install_cleanly(monkeypatch):
    negotiator = _negotiator(monkeypatch)
    block_ids = [[0]] * (1 + max(CSA_GROUPS))
    for gid in CSA_GROUPS:
        block_ids[gid] = list(ROWS)

    negotiator._assert_peer_fetch_groups_agree(7, block_ids)


def test_a_drifting_layer_fails_closed(monkeypatch):
    """One layer on different blocks would be read from the wrong pages."""
    negotiator = _negotiator(monkeypatch)
    block_ids = [[0]] * (1 + max(CSA_GROUPS))
    for gid in CSA_GROUPS:
        block_ids[gid] = list(ROWS)
    block_ids[CSA_GROUPS[-1]] = [11, 12, 99, 14]

    with pytest.raises(RuntimeError, match=r"one representative row list"):
        negotiator._assert_peer_fetch_groups_agree(7, block_ids)


def test_a_short_layer_fails_closed(monkeypatch):
    """A page-count disagreement is the same fault, caught before the copy."""
    negotiator = _negotiator(monkeypatch)
    block_ids = [[0]] * (1 + max(CSA_GROUPS))
    for gid in CSA_GROUPS:
        block_ids[gid] = list(ROWS)
    block_ids[CSA_GROUPS[1]] = ROWS[:2]

    with pytest.raises(RuntimeError, match=r"2 vs 4 rows"):
        negotiator._assert_peer_fetch_groups_agree(7, block_ids)


def test_non_peer_fetch_groups_are_ignored(monkeypatch):
    """Only the layers the copy engine replays rows for are constrained."""
    negotiator = _negotiator(monkeypatch)
    block_ids = [[0]] * (1 + max(CSA_GROUPS))
    for gid in CSA_GROUPS:
        block_ids[gid] = list(ROWS)
    block_ids[0] = [777, 888]  # full attention: its own block table

    negotiator._assert_peer_fetch_groups_agree(7, block_ids)
