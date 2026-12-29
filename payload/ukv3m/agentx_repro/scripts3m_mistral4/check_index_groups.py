"""Verify the indexer -> main-cache mapping used for warm-page collection."""
import json
import sys

from vllm.models.mistral.common.index_sharing import (
    clear_index_group_targets,
    index_group_targets,
)
from vllm.models.mistral.common.layer_spec import get_layer_specs
from vllm.models.mistral.mistral_large4.nvidia.model import _register_index_groups
from vllm.transformers_utils.configs.mistral import adapt_config_dict

cfg = adapt_config_dict(json.load(open(sys.argv[1])), {})
text = getattr(cfg, "text_config", cfg)
specs = get_layer_specs(text)
n = len(specs)
owners = {s.layer_idx for s in specs if not s.shares_kv}

for lo, hi in ((0, n), (0, 35), (35, n)):
    clear_index_group_targets()
    _register_index_groups(specs, lo, hi, "model.layers")
    leaders = [s.layer_idx for s in specs[lo:hi] if s.has_indexer]
    covered: list[str] = []
    for lead in leaders:
        tgts = index_group_targets(f"model.layers.{lead}.self_attn.indexer.k_cache")
        assert tgts, f"leader {lead} has no targets"
        covered.extend(tgts)
    idx = [int(t.split(".")[2]) for t in covered]
    assert all(i in owners for i in idx), (
        f"targets name layers without their own KV: "
        f"{sorted(set(idx) - owners)}"
    )
    expect = sorted({s.kv_source_layer for s in specs[lo:hi]})
    assert sorted(set(idx)) == expect, f"covered {sorted(set(idx))} != {expect}"
    # An anchor may be claimed twice (by its own group and by a sharing
    # layer); the collector keeps the first, so only the coverage set matters.
    dupes = sorted(i for i in set(idx) if idx.count(i) > 1)
    print(
        f"stage [{lo},{hi}): leaders={len(leaders)} distinct_caches={len(set(idx))} "
        f"(own-KV layers in stage={len(expect)}) duplicate_claims={dupes} OK"
    )

clear_index_group_targets()
_register_index_groups(specs, 35, n, "model.layers")
for lead in (35, 36, 39, 40):
    key = f"model.layers.{lead}.self_attn.indexer.k_cache"
    print(f"  leader {lead}: {[t.split('.')[2] for t in index_group_targets(key)]}")
print("the group that contains layer 39 must list cache 35, never 39")
