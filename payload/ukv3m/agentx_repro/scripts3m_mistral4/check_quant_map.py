"""Check that the ModelOpt mixed-precision layer map resolves Mistral prefixes."""
import json
import sys

from vllm.model_executor.layers.quantization.modelopt import ModelOptMixedPrecisionConfig

params = json.load(open(sys.argv[1]))
qc = params["quantization_config"]
cfg = ModelOptMixedPrecisionConfig.from_config(qc)
print("entries:", len(cfg.quantized_layers))
print("sample:", list(cfg.quantized_layers)[:3])

from vllm.models.mistral.mistral_large4.nvidia.model import _map_quant_config_layers

_map_quant_config_layers(cfg, "language_model")
print("after map:", list(cfg.quantized_layers)[:3])
for p in (
    "language_model.model.layers.0.self_attn.indexer.wq_b",
    "language_model.model.layers.0.self_attn.q_proj",
    "language_model.model.layers.0.self_attn.o_proj",
    "language_model.model.layers.0.mlp.gate_up_proj",
    "language_model.model.layers.1.mlp.experts",
    "language_model.model.layers.1.mlp.shared_experts.gate_up_proj",
    "language_model.model.layers.1.mlp.gate",
    "language_model.model.layers.0.self_attn.kv_b_proj",
):
    print(f"  {p} -> {cfg._resolve_quant_algo(p)}")
