# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.v1.unified_kv.pool_accounting import (
    UKV_ROW_OWNED_BY_DECODE,
    ConservedRowTable,
)

pytestmark = pytest.mark.cpu_test


def _table() -> ConservedRowTable:
    table = ConservedRowTable()
    table.install_request(
        "req",
        request_generation=4,
        rows_by_layer={0: [10, 11, 12], 1: [20, 21, 22]},
    )
    return table


def test_warm_publication_uses_decode_sentinel_and_preserves_layers():
    table = _table()
    table.mark_decode_owned(
        "req",
        request_generation=4,
        layer_index=0,
        logical_page_ids=(1,),
    )

    assert (
        table.read_row(
            "req",
            request_generation=4,
            layer_index=0,
            logical_page_id=1,
        )
        == UKV_ROW_OWNED_BY_DECODE
    )
    assert (
        table.read_row(
            "req",
            request_generation=4,
            layer_index=1,
            logical_page_id=1,
        )
        == 21
    )


def test_publish_swap_writes_payload_before_row_transition():
    table = _table()
    table.mark_decode_owned(
        "req",
        request_generation=4,
        layer_index=0,
        logical_page_ids=(1,),
    )
    writes: list[tuple[str, int, int, bytes]] = []

    result = table.publish_swap(
        "req",
        request_generation=4,
        layer_index=0,
        incoming_page_id=0,
        victim_page_id=1,
        expected_incoming_block=10,
        victim_payload=b"victim",
        payload_writer=lambda *args: writes.append(args),
    )

    assert result.p_block_id == 10
    assert writes == [("req", 0, 10, b"victim")]
    assert (
        table.read_row(
            "req",
            request_generation=4,
            layer_index=0,
            logical_page_id=0,
        )
        == UKV_ROW_OWNED_BY_DECODE
    )
    assert (
        table.read_row(
            "req",
            request_generation=4,
            layer_index=0,
            logical_page_id=1,
        )
        == 10
    )
    assert (
        table.payload(
            "req",
            request_generation=4,
            layer_index=0,
            block_id=10,
        )
        == b"victim"
    )
    assert table.epoch("req", layer_index=0) % 2 == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"expected_incoming_block": 99},
        {"expected_victim_block": 12},
    ],
)
def test_publish_swap_rejects_stale_expected_old_rows(kwargs):
    table = _table()
    table.mark_decode_owned(
        "req",
        request_generation=4,
        layer_index=0,
        logical_page_ids=(1,),
    )
    expected = {"expected_incoming_block": 10}
    expected.update(kwargs)
    with pytest.raises(RuntimeError, match="expected-old"):
        table.publish_swap(
            "req",
            request_generation=4,
            layer_index=0,
            incoming_page_id=0,
            victim_page_id=1,
            victim_payload=b"victim",
            payload_writer=lambda *_: None,
            **expected,
        )


def test_row_table_rejects_generation_and_cross_layer_mutation():
    table = _table()
    with pytest.raises(RuntimeError, match="generation"):
        table.mark_decode_owned(
            "req",
            request_generation=3,
            layer_index=0,
            logical_page_ids=(0,),
        )

    table.mark_decode_owned(
        "req",
        request_generation=4,
        layer_index=0,
        logical_page_ids=(0,),
    )
    assert (
        table.read_row(
            "req",
            request_generation=4,
            layer_index=1,
            logical_page_id=0,
        )
        == 20
    )
