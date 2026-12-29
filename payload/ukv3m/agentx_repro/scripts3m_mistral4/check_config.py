"""Parse a Mistral params.json through vLLM's adapter and print the geometry
that the PP split and the KV-cache groups depend on."""
import json
import sys

from vllm.transformers_utils.configs.mistral import adapt_config_dict

path = sys.argv[1]
cfg_dict = json.load(open(path))
cfg = adapt_config_dict(cfg_dict, {})
text = getattr(cfg, "text_config", cfg)
print("arch:", cfg.architectures, "model_type:", cfg.model_type)
print("text arch:", text.architectures, "model_type:", text.model_type)
for k in (
    "hidden_size", "num_hidden_layers", "vocab_size", "qk_nope_head_dim",
    "qk_rope_head_dim", "kv_lora_rank", "v_head_dim", "num_attention_heads",
    "q_lora_rank", "index_topk", "index_n_heads", "index_head_dim",
    "indexer_norm_eps", "indexer_ssmax_scaling", "ssmax_scaling", "lerope",
    "softmax_tanh_gating", "n_routed_experts", "num_experts_per_tok",
    "moe_intermediate_size", "n_shared_experts", "first_k_dense_replace",
    "scoring_func", "topk_method", "n_group", "norm_topk_prob",
    "routed_scaling_factor", "fp8_kv_cache", "rms_norm_eps",
    "max_position_embeddings",
):
    print(f"  {k} = {getattr(text, k, '<missing>')}")
print("  rope_parameters =", getattr(text, "rope_parameters", None))

from vllm.models.mistral.common.layer_spec import get_layer_specs

specs = get_layer_specs(text)
n = len(specs)
shared = [s.layer_idx for s in specs if s.shares_kv]
print(f"layers={n} own_kv={n - len(shared)} shared_kv={len(shared)} -> {shared}")
print("kv anchors:", sorted({s.kv_source_layer for s in specs if s.shares_kv}))
print("indexer full:", sum(s.has_indexer for s in specs),
      "shared:", sum(s.use_sparse and not s.has_indexer for s in specs))
print("nope layers:", [s.layer_idx for s in specs if not s.use_rope][:10], "...")
print("moe layers:", sum(s.is_moe for s in specs))
for lo, hi in ((0, 35), (35, 72)):
    part = specs[lo:hi]
    own = sum(not s.shares_kv for s in part)
    print(f"stage [{lo},{hi}): layers={len(part)} own_mla={own} "
          f"shared={len(part) - own} full_idx={sum(s.has_indexer for s in part)} "
          f"shared_idx={sum(s.use_sparse and not s.has_indexer for s in part)} "
          f"first_has_indexer={part[0].has_indexer} "
          f"kv_sources_inside={all(lo <= s.kv_source_layer < hi for s in part)}")
