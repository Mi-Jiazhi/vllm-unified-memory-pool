import hashlib
import os
from pathlib import Path

import torch

from vllm.compilation import layout_graph
from vllm.config.scheduler import SchedulerConfig

root = Path(__file__).resolve().parent
tree = root / "tree"
expected = root / "layout_graph.py"
actual = tree / "vllm/compilation/layout_graph.py"
assert (
    hashlib.sha256(expected.read_bytes()).digest()
    == hashlib.sha256(actual.read_bytes()).digest()
)

assert Path(layout_graph.__file__).resolve() == actual.resolve()
scheduler = SchedulerConfig(
    max_model_len=1048576,
    is_encoder_decoder=False,
    enable_chunked_prefill=True,
    max_num_batched_tokens=2048,
    watermark=0.08,
)
assert scheduler.watermark == 0.08
assert os.environ.get("VLLM_DISABLE_LAYOUT_GRAPH", "0") != "1"
x = torch.ones(1024, device="cuda")
out = torch.empty_like(x)
random = torch.empty_like(x)


def fn():
    out.copy_(x.sin() + x.cos())


for keep_graphs in (False, True):
    cache = layout_graph.LayoutGraphCache(
        "deployment", max_layouts=1, keep_graphs=keep_graphs
    )
    for key in range(8):
        x.fill_(key + 1)
        cache.run(fn, (x, out), scalars=(key,))
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        cache.run(fn, (x, out), scalars=(key,))
        cache.run(fn, (x, out), scalars=(key,))
        random.exponential_()
        torch.cuda.synchronize()
        torch.testing.assert_close(out, x.sin() + x.cos())
        assert cache.enabled
        assert all(g is not None for g in cache.graphs.values())

print("patched hg15 capture/eviction/recapture/RNG: OK", flush=True)
print("graph module:", layout_graph.__file__, flush=True)
print("watermark config: 0.08", flush=True)
print("torch:", torch.__version__, flush=True)
