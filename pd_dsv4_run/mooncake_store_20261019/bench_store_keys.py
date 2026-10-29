"""Put/get many small GPU-resident keys through the local Mooncake store.

Mirrors one export's per-rank batch (thousands of 9344-byte C4A layer pages).
usage: bench_store_keys.py <num_keys> <key_bytes> [batch_keys] [big_keys big_bytes]
The first ``big_keys`` keys carry ``big_bytes`` (an indexer-group page among
C4A pages). Env: MC_* transport knobs; MOONCAKE_CONFIG_PATH as for vLLM.
"""

import json
import os
import sys
import time
import uuid

import torch
from mooncake.store import MooncakeDistributedStore, ReplicateConfig

num_keys, key_bytes = int(sys.argv[1]), int(sys.argv[2])
batch = int(sys.argv[3]) if len(sys.argv) > 3 else num_keys
big_keys = int(sys.argv[4]) if len(sys.argv) > 4 else 0
big_bytes = int(sys.argv[5]) if len(sys.argv) > 5 else key_bytes
key_sizes = [big_bytes] * big_keys + [key_bytes] * (num_keys - big_keys)
with open(os.environ["MOONCAKE_CONFIG_PATH"]) as fh:
    config = json.load(fh)
store = MooncakeDistributedStore()
assert (
    store.setup(
        "127.0.0.1",
        config["metadata_server"],
        0,
        2 << 30,
        config["protocol"],
        config["device_name"],
        config["master_server_address"],
    )
    == 0
)
stride = 216000
src = torch.randint(0, 255, (num_keys * stride,), dtype=torch.uint8, device="cuda")
dst = torch.zeros_like(src)
for tensor in (src, dst):
    assert store.register_buffer(tensor.data_ptr(), tensor.numel()) == 0
tag = uuid.uuid4().hex[:8]
keys = [f"bench-{tag}-{i}" for i in range(num_keys)]


def run(op, base):
    failed, start = 0, time.perf_counter()
    for lo in range(0, num_keys, batch):
        chunk = keys[lo : lo + batch]
        addrs = [[base + (lo + i) * stride] for i in range(len(chunk))]
        sizes = [[size] for size in key_sizes[lo : lo + len(chunk)]]
        if op == "put":
            res = store.batch_put_from_multi_buffers(
                chunk, addrs, sizes, ReplicateConfig()
            )
        else:
            res = store.batch_get_into_multi_buffers(chunk, addrs, sizes)
        failed += sum(1 for v in res if v < 0)
    return failed, time.perf_counter() - start


put_failed, put_s = run("put", src.data_ptr())
get_failed, get_s = run("get", dst.data_ptr())
view = lambda t: t.view(num_keys, stride)[:, :key_bytes]  # noqa: E731
same = bool(torch.equal(view(src), view(dst))) if not get_failed else None
mb = sum(key_sizes) / 1e6
print(
    f"keys={num_keys} bytes={key_bytes} batch={batch} "
    f"put_failed={put_failed} put={put_s:.2f}s ({mb / put_s:.0f} MB/s) "
    f"get_failed={get_failed} get={get_s:.2f}s ({mb / get_s:.0f} MB/s) same={same}",
    flush=True,
)
store.close()
