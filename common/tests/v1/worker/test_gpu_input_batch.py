# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import inspect
from collections.abc import Sequence

import numpy as np
import pytest
import torch

from vllm.platforms import current_platform
from vllm.sampling_params import SamplingParams
from vllm.utils.torch_utils import make_tensor_with_pad
from vllm.v1.pool.metadata import PoolingMetadata
from vllm.v1.sample.logits_processor import LogitsProcessors
from vllm.v1.sample.metadata import SamplingMetadata
from vllm.v1.utils import CpuGpuBuffer
from vllm.v1.worker.block_table import BlockTable, MultiGroupBlockTable
from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch

VOCAB_SIZE = 1024
NUM_OUTPUT_TOKENS = 20
MAX_PROMPT_SIZE = 100
DEVICE_TYPE = current_platform.device_type
DEVICES = [f"{DEVICE_TYPE}:{i}" for i in range(min(current_platform.device_count(), 2))]
MAX_NUM_PROMPT_TOKENS = 64


@pytest.mark.cpu_test
@pytest.mark.parametrize("num_groups", [0, 1, 3])
def test_cpu_slot_mapping_keeps_per_group_fallback(monkeypatch, num_groups):
    import vllm.v1.worker.block_table as block_table_module

    tables = MultiGroupBlockTable(
        max_num_reqs=2,
        max_model_len=128,
        max_num_batched_tokens=4,
        pin_memory=False,
        device=torch.device("cpu"),
        block_sizes=[16] * num_groups,
        kernel_block_sizes=[16] * num_groups,
        max_num_blocks=[8] * num_groups,
    )
    calls = []

    def compute(table, num_reqs, query_start_loc, positions, **kwargs):
        calls.append((table, num_reqs, query_start_loc, positions, kwargs))

    # Without Triton its decorator leaves an ordinary, non-subscriptable function.
    monkeypatch.setattr(
        block_table_module, "_compute_slot_mapping_all_groups_kernel", lambda: None
    )
    monkeypatch.setattr(BlockTable, "compute_slot_mapping", compute)
    query_start_loc = torch.tensor([0, 1, 2], dtype=torch.int32)
    positions = torch.tensor([15, 31], dtype=torch.int64)
    query_cpu, positions_cpu = query_start_loc.numpy(), positions.numpy()
    tables.compute_slot_mapping(2, query_start_loc, positions, query_cpu, positions_cpu)
    assert len(calls) == num_groups
    for table, call in zip(tables.block_tables, calls):
        assert call[0] is table and call[1] == 2
        assert call[2] is query_start_loc and call[3] is positions
        assert call[4]["query_start_loc_cpu"] is query_cpu
        assert call[4]["positions_cpu"] is positions_cpu
    assert tables._slot_mapping_metadata is None


def _compare_objs(obj1, obj2, skip: Sequence = ("logitsprocs", "batch_update_builder")):
    attrs = inspect.getmembers(obj1, lambda a: not (inspect.isroutine(a)))
    attr_names = set(
        [a[0] for a in attrs if not (a[0].startswith("__") and a[0].endswith("__"))]
    )
    for attr_name in attr_names:
        if attr_name in skip:
            continue

        a = getattr(obj1, attr_name)
        b = getattr(obj2, attr_name)

        is_same = False
        if isinstance(a, torch.Tensor):
            if a.numel() == 0 or b.numel() == 0:
                is_same = a.numel() == 0 and b.numel() == 0
            elif torch.allclose(a, b):
                is_same = True
        elif isinstance(a, np.ndarray):
            if np.allclose(a, b):
                is_same = True
        elif isinstance(a, MultiGroupBlockTable):
            for a_i, b_i in zip(a.block_tables, b.block_tables):
                _compare_objs(a_i, b_i)
            is_same = True
        elif isinstance(a, (BlockTable, SamplingMetadata, PoolingMetadata)):
            _compare_objs(a, b)
            is_same = True  # if we make it here must be same
        elif a == b:
            is_same = True
        elif isinstance(a, CpuGpuBuffer):
            is_same = np.allclose(a.np, b.np) and torch.allclose(a.gpu, b.gpu)
        assert is_same, (
            f"Attribute {attr_name} is different in {obj1} and {obj2}: {a} != {b}"
        )


def _remove_requests(
    input_batch: InputBatch, batch_size: int, reqs: list[CachedRequestState]
) -> set[str]:
    """
    Remove some requests randomly from the batch and returns
    set of request removed
    """

    num_reqs_to_remove = np.random.randint(0, batch_size)
    req_indices_to_remove: set[int] = set()
    for _ in range(num_reqs_to_remove):
        req_index_to_remove = np.random.randint(0, batch_size)
        req_indices_to_remove.add(req_index_to_remove)

    req_ids_to_remove: set[str] = set()
    for index in req_indices_to_remove:
        input_batch.remove_request(reqs[index].req_id)
        req_ids_to_remove.add(reqs[index].req_id)
    return req_ids_to_remove


def _construct_expected_sampling_metadata(
    reqs: list[CachedRequestState],
    req_ids_retained: set[int],
    req_id_index_in_input_batch: dict[str, int],
    device: torch.device,
) -> SamplingMetadata:
    """
    Constructs and returns the expected SamplingMetadata for this
    batch.
    """
    num_reqs = len(req_ids_retained)
    output_token_ids: list[list[int]] = [list() for _ in range(num_reqs)]
    prompt_token_ids: list[list[int]] = [list() for _ in range(num_reqs)]
    presence_penalties = [0.0 for _ in range(num_reqs)]
    frequency_penalties = [0.0 for _ in range(num_reqs)]
    repetition_penalties = [1.0 for _ in range(num_reqs)]
    top_k = [0 for _ in range(num_reqs)]
    top_p = [0.0 for _ in range(num_reqs)]
    temperature = [0.0 for _ in range(num_reqs)]
    min_tokens = {}
    logit_bias = [None] * num_reqs
    allowed_token_ids_mask = torch.zeros(
        num_reqs, VOCAB_SIZE, dtype=torch.bool, device=device
    )
    bad_words_token_ids = {}
    for req in reqs:
        if req.req_id not in req_ids_retained:
            continue
        index_in_input_batch = req_id_index_in_input_batch[req.req_id]
        output_token_ids[index_in_input_batch] = req.output_token_ids
        prompt_token_ids[index_in_input_batch] = req.prompt_token_ids
        presence_penalties[index_in_input_batch] = req.sampling_params.presence_penalty
        frequency_penalties[index_in_input_batch] = (
            req.sampling_params.frequency_penalty
        )
        repetition_penalties[index_in_input_batch] = (
            req.sampling_params.repetition_penalty
        )
        top_k[index_in_input_batch] = req.sampling_params.top_k
        top_p[index_in_input_batch] = req.sampling_params.top_p
        temperature[index_in_input_batch] = req.sampling_params.temperature
        min_tokens[index_in_input_batch] = (
            req.sampling_params.min_tokens,
            req.sampling_params.all_stop_token_ids,
        )
        logit_bias[index_in_input_batch] = req.sampling_params.logit_bias
        if req.sampling_params.allowed_token_ids:
            allowed_token_ids_mask[index_in_input_batch][
                req.sampling_params.allowed_token_ids
            ] = True
        if req.sampling_params.bad_words_token_ids:
            bad_words_token_ids[index_in_input_batch] = (
                req.sampling_params.bad_words_token_ids
            )

    return SamplingMetadata(
        temperature=torch.tensor(temperature, dtype=torch.float, device=device),
        all_greedy=False,
        all_random=True,
        top_p=None
        if all(x == 1.0 for x in top_p)
        else torch.tensor(top_p, dtype=torch.float, device=device),
        top_k=None
        if all(x == 0 for x in top_k)
        else torch.tensor(top_k, dtype=torch.int, device=device),
        generators={},
        max_num_logprobs=0,
        prompt_token_ids=make_tensor_with_pad(
            prompt_token_ids,
            pad=VOCAB_SIZE,
            device=torch.device(device),
            dtype=torch.int64,
        ),
        frequency_penalties=torch.tensor(
            frequency_penalties, dtype=torch.float, device=device
        ),
        presence_penalties=torch.tensor(
            presence_penalties, dtype=torch.float, device=device
        ),
        repetition_penalties=torch.tensor(
            repetition_penalties, dtype=torch.float, device=device
        ),
        output_token_ids=output_token_ids,
        spec_token_ids=[[] for _ in range(len(output_token_ids))],
        no_penalties=(
            all(x == 0 for x in presence_penalties)
            and all(x == 0 for x in frequency_penalties)
            and all(x == 1 for x in repetition_penalties)
        ),
        allowed_token_ids_mask=allowed_token_ids_mask,
        bad_words_token_ids=bad_words_token_ids,
        logitsprocs=LogitsProcessors(),
    )


def _create_sampling_params():
    return SamplingParams(
        top_k=np.random.randint(1, 10),
        top_p=np.random.uniform(0.0, 1.0),
        presence_penalty=np.random.uniform(-2.0, 2.0),
        repetition_penalty=np.random.uniform(0.0, 2.0),
        frequency_penalty=np.random.uniform(-2.0, 2.0),
        min_tokens=np.random.randint(1, 10),
        stop_token_ids=[
            np.random.randint(0, VOCAB_SIZE) for _ in range(np.random.randint(10))
        ],
        logit_bias={0: np.random.uniform(-3.0, 3.0)},
    )


def _construct_cached_request_state(req_id_suffix: int):
    prompt_token_ids = [
        np.random.randint(0, VOCAB_SIZE)
        for _ in range(np.random.randint(0, MAX_PROMPT_SIZE))
    ]
    output_token_ids = [
        np.random.randint(0, VOCAB_SIZE)
        for _ in range(np.random.randint(0, NUM_OUTPUT_TOKENS))
    ]
    return CachedRequestState(
        req_id=f"req_id_{req_id_suffix}",
        prompt_token_ids=prompt_token_ids,
        sampling_params=_create_sampling_params(),
        pooling_params=None,
        mm_features=[],
        block_ids=([],),
        generator=None,
        num_computed_tokens=len(output_token_ids),
        output_token_ids=output_token_ids,
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("batch_size", [1, 2, 32, 64])
def test_sampling_metadata_in_input_batch(device: str, batch_size: int):
    """
    Tests the logic for managing sampling metadata in the InputBatch.

    This test involves adding a set of requests to the InputBatch,
    followed by removing a subset of them. Afterward, the batch is compacted,
    and the `make_sampling_metadata` method is invoked on the batch. The
    output of `make_sampling_metadata` is then compared against the expected
    results to ensure correctness.

    Note: Ignore logits processor logic, which is tested separately
    """
    input_batch: InputBatch = InputBatch(
        max_num_reqs=batch_size,
        max_model_len=1024,
        max_num_batched_tokens=1024,
        device=torch.device(device),
        vocab_size=1024,
        block_sizes=[1],
        kernel_block_sizes=[1],
    )
    reqs: list[CachedRequestState] = []
    req_id_reqs = {}
    req_id_output_token_ids = {}

    # Add requests
    for req_index in range(batch_size):
        req: CachedRequestState = _construct_cached_request_state(req_index)
        assigned_req_index = input_batch.add_request(req)
        assert req_index == assigned_req_index
        reqs.append(req)
        req_id_reqs[req.req_id] = req
        req_id_output_token_ids[req.req_id] = req.output_token_ids

    # Remove some requests
    req_ids_to_remove = _remove_requests(input_batch, batch_size, reqs)
    req_ids_retained = set(req_id_reqs.keys()) - req_ids_to_remove

    # Compact the input batch
    input_batch.condense()

    # Generate the sampling metadata
    sampling_metadata = input_batch._make_sampling_metadata()

    # Create expected output.
    expected_sampling_metadata = _construct_expected_sampling_metadata(
        reqs, req_ids_retained, input_batch.req_id_to_index, device=torch.device(device)
    )

    def same(t1: torch.Tensor | None, t2: torch.Tensor | None) -> bool:
        return (t1 is None and t2 is None) or (
            t1 is not None and t2 is not None and torch.allclose(t1, t2)
        )

    # Assert the actual and expected output.
    assert torch.allclose(
        expected_sampling_metadata.temperature, sampling_metadata.temperature
    )
    assert same(expected_sampling_metadata.top_p, sampling_metadata.top_p)
    assert same(expected_sampling_metadata.top_k, sampling_metadata.top_k)
    assert torch.allclose(
        expected_sampling_metadata.frequency_penalties,
        sampling_metadata.frequency_penalties,
    )
    assert torch.allclose(
        expected_sampling_metadata.presence_penalties,
        sampling_metadata.presence_penalties,
    )
    assert torch.allclose(
        expected_sampling_metadata.repetition_penalties,
        sampling_metadata.repetition_penalties,
    )
    assert torch.allclose(
        expected_sampling_metadata.prompt_token_ids, sampling_metadata.prompt_token_ids
    )
    assert (
        expected_sampling_metadata.output_token_ids
        == sampling_metadata.output_token_ids
    )
    assert expected_sampling_metadata.no_penalties == sampling_metadata.no_penalties
    if sampling_metadata.allowed_token_ids_mask:
        assert torch.allclose(
            expected_sampling_metadata.allowed_token_ids_mask,
            sampling_metadata.allowed_token_ids_mask,
        )
    assert (
        expected_sampling_metadata.bad_words_token_ids
        == sampling_metadata.bad_words_token_ids
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("batch_size", [32])
@pytest.mark.parametrize("swap_list", [((0, 1),)])
def test_swap_states_in_input_batch(device: str, batch_size: int, swap_list: list):
    """
    Tests the logic for managing sampling metadata in the InputBatch.

    This test involves adding a set of requests to the InputBatch,
    followed by removing a subset of them. Afterward, the batch is compacted,
    and the `make_sampling_metadata` method is invoked on the batch. The
    output of `make_sampling_metadata` is then compared against the expected
    results to ensure correctness.

    Note: Ignore logits processor logic, which is tested separately
    """
    input_batch: InputBatch = InputBatch(
        max_num_reqs=batch_size,
        max_model_len=1024,
        max_num_batched_tokens=1024,
        device=torch.device(device),
        vocab_size=1024,
        block_sizes=[1],
        kernel_block_sizes=[1],
    )
    ref_input_batch: InputBatch = InputBatch(
        max_num_reqs=batch_size,
        max_model_len=1024,
        max_num_batched_tokens=1024,
        device=torch.device(device),
        vocab_size=1024,
        block_sizes=[1],
        kernel_block_sizes=[1],
    )

    reqs: list[CachedRequestState] = []
    req_id_reqs = {}
    req_id_output_token_ids = {}
    # Add requests
    for req_index in range(batch_size):
        req: CachedRequestState = _construct_cached_request_state(req_index)
        assigned_req_index = input_batch.add_request(req)
        assert assigned_req_index == req_index
        reqs.append(req)
        req_id_reqs[req.req_id] = req
        req_id_output_token_ids[req.req_id] = req.output_token_ids

    reordered_reqs = reqs.copy()
    for swap_pair in swap_list:
        reordered_reqs[swap_pair[0]], reordered_reqs[swap_pair[1]] = (
            reordered_reqs[swap_pair[1]],
            reordered_reqs[swap_pair[0]],
        )
        input_batch.swap_states(swap_pair[0], swap_pair[1])

    for req_index in range(batch_size):
        req = reordered_reqs[req_index]
        assigned_req_index = ref_input_batch.add_request(req)
        assert assigned_req_index == req_index

    input_batch.refresh_metadata()
    ref_input_batch.refresh_metadata()
    # Swapping marks rows for upload even if both rows contain only zeros.
    # Compare both batches after committing their pending table writes.
    input_batch.block_table.commit_block_table(batch_size)
    ref_input_batch.block_table.commit_block_table(batch_size)

    _compare_objs(input_batch, ref_input_batch)


def _construct_pooling_request(req_id_suffix: int, pooling_params=None):
    from vllm.pooling_params import PoolingParams

    prompt_token_ids = [
        np.random.randint(0, VOCAB_SIZE)
        for _ in range(np.random.randint(10, MAX_PROMPT_SIZE))
    ]
    return CachedRequestState(
        req_id=f"pool_req_{req_id_suffix}",
        prompt_token_ids=prompt_token_ids,
        sampling_params=None,
        pooling_params=pooling_params or PoolingParams(task="classify"),
        mm_features=[],
        block_ids=([],),
        generator=None,
        num_computed_tokens=0,
        output_token_ids=[],
    )


@pytest.mark.parametrize("device", DEVICES)
def test_pooling_prompt_lens_not_aliased(device: str):
    """Verify that prompt_lens in PoolingMetadata does not share memory
    with the internal num_prompt_tokens pinned buffer. Guards against possible
    non-determinism in pooling metadata due to mutations to the internal buffer.
    """
    batch_size = 4
    input_batch = InputBatch(
        max_num_reqs=batch_size * 2,
        max_model_len=MAX_PROMPT_SIZE + NUM_OUTPUT_TOKENS,
        max_num_batched_tokens=batch_size * (MAX_PROMPT_SIZE + NUM_OUTPUT_TOKENS),
        device=torch.device(device),
        vocab_size=VOCAB_SIZE,
        block_sizes=[16],
        kernel_block_sizes=[16],
        is_pooling_model=True,
    )

    reqs = []
    # Add requests
    for i in range(batch_size):
        req = _construct_pooling_request(i)
        input_batch.add_request(req)
        reqs.append(req)
    input_batch.refresh_metadata()

    # prompt_lens must be a snapshot
    metadata = input_batch.get_pooling_metadata()
    prompt_lens_snapshot = metadata.prompt_lens.clone()

    # Mutate the internal buffer (simulates next batch adding new requests)
    input_batch.num_prompt_tokens_cpu_tensor.fill_(999)

    # prompt_lens must be unaffected by the mutation
    assert torch.equal(metadata.prompt_lens, prompt_lens_snapshot), (
        "prompt_lens shares memory with internal pinned buffer; "
        "mutations to num_prompt_tokens_cpu_tensor corrupted prompt_lens. "
        f"Expected {prompt_lens_snapshot}, got {metadata.prompt_lens}"
    )


@pytest.mark.parametrize(
    ("pooling_params", "expect_device_prompt_token_ids", "expect_cpu_prompt_token_ids"),
    [
        ({"task": "classify"}, False, False),
        ({"task": "classify", "requires_token_ids": True}, True, True),
    ],
)
def test_pooling_metadata_token_id_buffers(
    pooling_params: dict[str, object],
    expect_device_prompt_token_ids: bool,
    expect_cpu_prompt_token_ids: bool,
):
    from vllm.pooling_params import PoolingParams

    input_batch = InputBatch(
        max_num_reqs=1,
        max_model_len=MAX_PROMPT_SIZE + NUM_OUTPUT_TOKENS,
        max_num_batched_tokens=MAX_PROMPT_SIZE + NUM_OUTPUT_TOKENS,
        device=torch.device("cpu"),
        vocab_size=VOCAB_SIZE,
        block_sizes=[16],
        kernel_block_sizes=[16],
        is_pooling_model=True,
    )
    req = _construct_pooling_request(0, PoolingParams(**pooling_params))
    input_batch.add_request(req)
    input_batch.refresh_metadata()

    metadata = input_batch.get_pooling_metadata()
    if expect_device_prompt_token_ids:
        assert input_batch.sampling_metadata.prompt_token_ids is not None
        assert metadata.prompt_token_ids is not None
        assert metadata.get_prompt_token_ids()[0].tolist() == req.prompt_token_ids
    else:
        assert input_batch.sampling_metadata.prompt_token_ids is None
        assert metadata.prompt_token_ids is None

    if expect_cpu_prompt_token_ids:
        assert metadata.prompt_token_ids_cpu is not None
        assert metadata.get_prompt_token_ids_cpu()[0].tolist() == req.prompt_token_ids
    else:
        assert metadata.prompt_token_ids_cpu is None


def test_patch_block_table_entries_noops_for_departed_request():
    # A unified-KV writeback can complete after its request left the batch;
    # the persistent-table patch must be dropped (the row may already belong
    # to another request) instead of raising.
    input_batch = InputBatch(
        max_num_reqs=2,
        max_model_len=64,
        max_num_batched_tokens=64,
        device=torch.device("cpu"),
        vocab_size=VOCAB_SIZE,
        block_sizes=[16],
        kernel_block_sizes=[16],
    )
    req = CachedRequestState(
        req_id="req_id_departed",
        prompt_token_ids=[1, 2, 3],
        sampling_params=_create_sampling_params(),
        pooling_params=None,
        mm_features=[],
        block_ids=([10, 11, 12, 13],),
        generator=None,
        num_computed_tokens=3,
        output_token_ids=[4],
    )
    input_batch.add_request(req)
    input_batch.patch_block_table_entries(req, 0, [1], [99])
    assert req.block_ids[0][1] == 99

    input_batch.remove_request(req.req_id)
    assert req.req_id not in input_batch.req_id_to_index

    # Must not raise, and the persistent table must stay untouched.
    input_batch.patch_block_table_entries(req, 0, [2], [77])
    assert req.block_ids[0][2] == 77
    row = input_batch.block_table[0].block_table.np[0]
    assert 77 not in row


def _park_batch(block_size: int = 16, kernel_block_size: int = 16) -> InputBatch:
    return InputBatch(
        max_num_reqs=4,
        max_model_len=256,
        max_num_batched_tokens=64,
        device=torch.device("cpu"),
        vocab_size=VOCAB_SIZE,
        block_sizes=[block_size],
        kernel_block_sizes=[kernel_block_size],
    )


def _park_request(req_id: str, block_ids: list[int]) -> CachedRequestState:
    return CachedRequestState(
        req_id=req_id,
        prompt_token_ids=[1, 2, 3],
        sampling_params=_create_sampling_params(),
        pooling_params=None,
        mm_features=[],
        block_ids=(block_ids,),
        generator=None,
        num_computed_tokens=3,
        output_token_ids=[4],
    )


def _row(input_batch: InputBatch, req: CachedRequestState) -> list[int]:
    table = input_batch.block_table[0]
    index = input_batch.req_id_to_index[req.req_id]
    return table.block_table.np[index, : table.num_blocks_per_row[index]].tolist()


def test_parked_request_comes_back_with_its_live_row():
    input_batch = _park_batch()
    req = _park_request("parked", [10, 11, 12, 13])
    input_batch.add_request(req)
    # Unified KV permutes the table row without touching the Python list.
    input_batch.block_table[0].block_table.np[0, 1] = 55

    input_batch.park_requests([req])
    input_batch.condense()
    assert req.req_id not in input_batch.req_id_to_index
    assert req.block_ids[0] == [10, 11, 12, 13]
    # Its old row now serves somebody else; the next step grew it by a block.
    other = _park_request("other", [20, 21])
    input_batch.add_request(other)
    req.block_ids[0].append(14)

    input_batch.add_request(req)
    input_batch.condense()
    assert req.parked_block_rows is None
    assert _row(input_batch, req) == [10, 55, 12, 13, 14]
    assert _row(input_batch, other) == [20, 21]


def test_park_and_restore_many_rows_at_once():
    input_batch = _park_batch()
    reqs = [
        _park_request(f"r{i}", list(range(10 * i, 10 * i + i + 1))) for i in range(4)
    ]
    for req in reqs:
        input_batch.add_request(req)
    input_batch.park_requests([reqs[1], reqs[3]])
    input_batch.condense()
    input_batch.refresh_metadata()
    assert set(input_batch.req_id_to_index) == {"r0", "r2"}

    input_batch.park_requests([reqs[0]])
    for req in (reqs[3], reqs[1]):
        input_batch.add_request(req)
    input_batch.condense()
    input_batch.refresh_metadata()
    assert set(input_batch.req_id_to_index) == {"r1", "r2", "r3"}
    for req in reqs[1:]:
        assert _row(input_batch, req) == req.block_ids[0]
    input_batch.add_request(reqs[0])
    input_batch.condense()
    input_batch.refresh_metadata()
    assert _row(input_batch, reqs[0]) == [0]


def test_patch_while_parked_makes_block_ids_authoritative():
    input_batch = _park_batch()
    req = _park_request("parked", [10, 11, 12, 13])
    input_batch.add_request(req)
    input_batch.block_table[0].block_table.np[0, 1] = 55
    input_batch.park_requests([req])

    input_batch.patch_block_table_entries(req, 0, [2], [77])
    assert req.parked_block_rows is None
    assert req.block_ids[0] == [10, 55, 77, 13]
    input_batch.add_request(req)
    input_batch.condense()
    assert _row(input_batch, req) == [10, 55, 77, 13]


@pytest.mark.cpu_test
def test_shared_device_block_tables_keep_own_host_rows():
    def tables() -> MultiGroupBlockTable:
        return MultiGroupBlockTable(
            max_num_reqs=4,
            max_model_len=128,
            max_num_batched_tokens=8,
            pin_memory=False,
            device=torch.device("cpu"),
            block_sizes=[16] * 3,
            kernel_block_sizes=[16] * 3,
            max_num_blocks=[8] * 3,
            stacked_group_families=[[1, 2]],
        )

    owner, other = tables(), tables()
    other.share_device_buffers(owner)
    for mine, theirs in zip(other.block_tables, owner.block_tables):
        assert mine.block_table.gpu.data_ptr() == theirs.block_table.gpu.data_ptr()
        assert mine.slot_mapping.gpu.data_ptr() == theirs.slot_mapping.gpu.data_ptr()
        assert mine.block_table.cpu.data_ptr() != theirs.block_table.cpu.data_ptr()
    owner.add_row(([1], [2], [3]), 0)
    owner.commit_block_table(1)
    other.add_row(([7], [8], [9]), 0)
    other.commit_block_table(1)
    # The device rows hold the last committer's; host rows stay separate.
    assert [t.block_table.gpu[0, 0].item() for t in owner.block_tables] == [7, 8, 9]
    assert [t.block_table.cpu[0, 0].item() for t in owner.block_tables] == [1, 2, 3]


def test_parked_hybrid_row_restores_kernel_blocks():
    input_batch = _park_batch(block_size=32, kernel_block_size=16)
    req = _park_request("parked", [3, 4])
    input_batch.add_request(req)
    assert _row(input_batch, req) == [6, 7, 8, 9]

    input_batch.park_requests([req])
    req.block_ids[0].append(5)
    input_batch.add_request(req)
    input_batch.condense()
    assert _row(input_batch, req) == [6, 7, 8, 9, 10, 11]
