"""Smoke test: one NVFP4 (group-16) grouped GEMM through the humming runtime."""
import torch

from vllm.utils.humming import (
    HummingInputSchema,
    HummingWeightSchema,
    WeightScale2Type,
    WeightScaleType,
    dtypes as hd,
    humming_forward,
    prepare_and_transform_humming_tensors,
)

E, N, K = 4, 256, 256
hw = HummingWeightSchema(
    b_dtype=hd.float4e2m1,
    bs_dtype=hd.float8e4m3,
    weight_scale_group_size=16,
    weight_scale_type=WeightScaleType.GROUP,
    weight_scale_2_type=WeightScale2Type.TENSOR,
)
cfg, t = prepare_and_transform_humming_tensors(
    tensors={
        "weight": torch.randint(
            0, 256, (E, N, K // 2), dtype=torch.uint8, device="cuda"
        ).view(torch.int32),
        "weight_scale": torch.ones(
            (E, N, K // 16), dtype=torch.float8_e4m3fn, device="cuda"
        ),
        "weight_scale_2": torch.ones((E,), dtype=torch.float32, device="cuda"),
    },
    shape_n=N,
    shape_k=K,
    weight_schema=hw,
    input_schema=HummingInputSchema(),
    num_experts=E,
    torch_dtype=torch.bfloat16,
    device="cuda",
)
out = humming_forward(
    inputs=torch.randn((8, K), dtype=torch.bfloat16, device="cuda"),
    config=cfg,
    sorted_ids=torch.arange(8, dtype=torch.int32, device="cuda"),
    expert_ids=torch.zeros((1,), dtype=torch.int32, device="cuda"),
    num_tokens_padded=torch.tensor([8], dtype=torch.int32, device="cuda"),
    top_k=1,
    compute_config={"gemm_type": "indexed"},
    **t,
)
torch.cuda.synchronize()
print("OK", out.shape, torch.isfinite(out).all().item())
