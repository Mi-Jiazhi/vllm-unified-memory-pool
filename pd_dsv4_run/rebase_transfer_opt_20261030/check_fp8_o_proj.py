"""Operator check: DeepSeek V4 Pro O projection, FP8 fp8_einsum vs bf16 einsum.

Loads a few layers' checkpoint wo_a (FP8 + E8M0 block scales), takes the TP
rank-0 slice, lays it out the way the DeepGEMM linear backend does
(deepgemm_post_process_fp8_weight_block, is_bmm=True), and compares
deep_gemm_fp8_o_proj (VLLM_DSV4_USE_DEEP_GEMM_O_PROJ=1) with bf16_o_proj on
random attention outputs. The error budget is that of FP8 block quantization
of the activation: a reference that quantizes the activation the same way and
then runs the bf16 einsum sets it.

Usage: CUDA_VISIBLE_DEVICES=7 .venv/bin/python check_fp8_o_proj.py [layers...]
"""

import json
import os
import sys

import torch
import torch.nn as nn
from safetensors import safe_open

SNAPSHOT = (
    "/dockerdata/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4-Pro/"
    "snapshots/b5968e9190ef611bbf34a7229255be88a0e937c1"
)
TP = 4
TOKENS = 64
MAX_POS = 65536


def main() -> int:
    os.environ["VLLM_DSV4_USE_DEEP_GEMM_O_PROJ"] = "1"
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        deepgemm_post_process_fp8_weight_block,
    )
    from vllm.models.deepseek_v4.nvidia.ops import o_proj
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import _fused_inverse_rope_gptj

    layers = [int(x) for x in sys.argv[1:]] or [0, 1, 30, 31, 60]
    with open(f"{SNAPSHOT}/config.json") as fh:
        cfg = json.load(fh)
    with open(f"{SNAPSHOT}/model.safetensors.index.json") as fh:
        index = json.load(fh)["weight_map"]
    n_local_heads = cfg["num_attention_heads"] // TP
    groups = cfg["o_groups"] // TP
    heads_per_group = n_local_heads // groups
    head_dim = cfg["head_dim"]
    rope = cfg["qk_rope_head_dim"]
    rank = cfg["o_lora_rank"]
    block = tuple(cfg["quantization_config"]["weight_block_size"])
    recipe, tma_aligned = o_proj.compute_fp8_einsum_recipe()
    print(
        f"TP{TP} rank 0: {n_local_heads} heads, {groups} groups x {heads_per_group} "
        f"heads, head_dim {head_dim} (rope {rope}), o_lora_rank {rank}, "
        f"block {block}, recipe {recipe}, tma_aligned_scales {tma_aligned}"
    )

    torch.manual_seed(0)
    device = torch.device("cuda")
    inv_freq = 1.0 / (10000 ** (torch.arange(0, rope, 2, device=device) / rope))
    freqs = torch.outer(torch.arange(MAX_POS, device=device).float(), inv_freq)
    cos_sin = torch.cat([freqs.cos(), freqs.sin()], dim=-1).contiguous()
    positions = torch.randint(0, MAX_POS, (TOKENS,), device=device)
    o = torch.randn(TOKENS, n_local_heads, head_dim, device=device).to(torch.bfloat16)

    def module(weight, scale):
        m = nn.Module()
        m.weight = nn.Parameter(weight, requires_grad=False)
        m.weight_scale_inv = nn.Parameter(scale, requires_grad=False)
        return m

    def rel(a, b):
        return ((a.float() - b.float()).norm() / b.float().norm()).item()

    # Activation-only quantization, the way fused_inv_rope_fp8_quant does it:
    # per 128-element block, a power-of-two scale >= amax / 448.
    o_inv = _fused_inverse_rope_gptj(o, positions, cos_sin, rope).view(
        TOKENS, groups, -1, 128
    )
    amax = o_inv.float().abs().amax(-1, keepdim=True).clamp_min(1e-12)
    scale = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    o_q = ((o_inv.float() / scale).to(torch.float8_e4m3fn).float() * scale).view(
        TOKENS, groups, -1
    )

    ok = True
    for layer in layers:
        name = f"layers.{layer}.attn.wo_a"
        with safe_open(
            f"{SNAPSHOT}/{index[name + '.weight']}", "pt", device="cuda"
        ) as f:
            weight = f.get_tensor(name + ".weight")
            weight_scale = f.get_tensor(name + ".scale")
        rows = groups * rank
        weight = weight[:rows].contiguous()
        weight_scale = weight_scale[: rows // block[0]].contiguous()

        ref_wo_a = module(weight, weight_scale)
        ref = o_proj.bf16_o_proj(
            o,
            positions,
            cos_sin,
            ref_wo_a,
            nn.Identity(),
            n_groups=groups,
            rope_dim=rope,
            o_lora_rank=rank,
        )
        w_bf16 = ref_wo_a._dsv4_wo_a_bf16_cuda
        act_only = torch.einsum("tgd,grd->tgr", o_q.to(torch.bfloat16), w_bf16).flatten(
            1
        )

        dg_weight, dg_scale = deepgemm_post_process_fp8_weight_block(
            weight.clone(),
            weight_scale.clone(),
            block,
            use_e8m0=True,
            is_bmm=True,
            bmm_batch_size=groups,
        )
        fp8_wo_a = module(dg_weight, dg_scale)
        out = o_proj.deep_gemm_fp8_o_proj(
            o,
            positions,
            cos_sin,
            fp8_wo_a,
            nn.Identity(),
            n_groups=groups,
            heads_per_group=heads_per_group,
            nope_dim=head_dim - rope,
            rope_dim=rope,
            o_lora_rank=rank,
            einsum_recipe=recipe,
            tma_aligned_scales=tma_aligned,
        )
        torch.accelerator.synchronize()
        e_fp8, e_act, e_same = rel(out, ref), rel(act_only, ref), rel(out, act_only)
        bf16_cache = hasattr(fp8_wo_a, "_dsv4_wo_a_bf16_cuda")
        passed = e_fp8 <= 1.5 * e_act + 1e-3 and e_same < 1e-2 and not bf16_cache
        ok &= passed
        print(
            f"layer {layer:2d}: wo_a {tuple(weight.shape)} {weight.dtype}, scale "
            f"{tuple(weight_scale.shape)} {weight_scale.dtype} -> DeepGEMM "
            f"{tuple(dg_weight.shape)}; rel err fp8 vs bf16 {e_fp8:.4%}, "
            f"activation-quant-only vs bf16 {e_act:.4%}, fp8 vs activation-quant-only "
            f"{e_same:.4%}; bf16 cache on fp8 module: {bf16_cache} -> "
            f"{'PASS' if passed else 'FAIL'}"
        )

    # D7: a wo_a not laid out by the DeepGEMM backend fails at first use.
    try:
        o_proj.deep_gemm_fp8_o_proj(
            o,
            positions,
            cos_sin,
            module(weight, weight_scale),
            nn.Identity(),
            n_groups=groups,
            heads_per_group=heads_per_group,
            nope_dim=head_dim - rope,
            rope_dim=rope,
            o_lora_rank=rank,
            einsum_recipe=recipe,
            tma_aligned_scales=tma_aligned,
        )
        print("2-D checkpoint wo_a: no error -> FAIL")
        ok = False
    except RuntimeError as exc:
        print(f"2-D checkpoint wo_a: RuntimeError -> PASS ({exc})")
    print("OVERALL", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
