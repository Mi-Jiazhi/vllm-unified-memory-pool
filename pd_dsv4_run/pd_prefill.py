# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PD-disaggregation PREFILL instance for DeepSeek-V4-Flash-FP8 (TP=4).

Prefills prompts, stores MLA KV latent to shared storage via ExampleConnector,
and writes prompt+first-token to output.txt for the decode instance.

Run on GPUs 0-3 (see run_pd_dsv4.sh). No DeepGEMM anywhere.
"""

from vllm import LLM, SamplingParams
from vllm.config import KVTransferConfig

MODEL = "sgl-project/DeepSeek-V4-Flash-FP8"
STORAGE = "pd_dsv4_run/kv_storage"
OUTPUT = "pd_dsv4_run/output.txt"


def read_prompts():
    return [
        "Hello, my name is",
        "The capital of France is",
        "Explain what a large language model is in one sentence:",
        "The three primary colors are",
    ]


def main():
    prompts = read_prompts()
    # max_tokens=1: prefill only produces the first token, decode instance
    # continues generation from the transferred KV.
    sampling_params = SamplingParams(temperature=0, max_tokens=1)

    llm = LLM(
        model=MODEL,
        trust_remote_code=True,
        tensor_parallel_size=4,
        enable_expert_parallel=True,
        tokenizer_mode="deepseek_v4",
        moe_backend="triton",
        linear_backend="triton",
        kv_cache_dtype="fp8",
        enforce_eager=True,
        gpu_memory_utilization=0.9,
        max_model_len=4096,
        dynamic_sparse_token_budget=0,
        kv_transfer_config=KVTransferConfig(
            kv_connector="ExampleConnector",
            kv_role="kv_both",
            kv_connector_extra_config={"shared_storage_path": STORAGE},
        ),
    )

    outputs = llm.generate(prompts, sampling_params)

    new_prompts = []
    print("=" * 40)
    for o in outputs:
        new_prompts.append(o.prompt + o.outputs[0].text)
        print(f"Prompt: {o.prompt!r} -> {o.outputs[0].text!r}")

    with open(OUTPUT, "w") as f:
        for p in new_prompts:
            f.write(p + "\n")
    print(f"Saved {len(new_prompts)} prompts to {OUTPUT}")


if __name__ == "__main__":
    main()
