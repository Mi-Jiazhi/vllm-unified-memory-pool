# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Collect DeepSeek V4 prefill/decode per-layer indexer top-k traces."""

from vllm import LLM, SamplingParams

MODEL = "sgl-project/DeepSeek-V4-Flash-FP8"


def main() -> None:
    prompt = "The quick brown fox jumps over the lazy dog. " * 1100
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
        max_model_len=16384,
        dynamic_sparse_token_budget=0,
    )
    outputs = llm.generate(
        [prompt],
        # The first generated token is sampled from the prefill output, so
        # max_tokens=21 produces 20 subsequent decode forwards.
        SamplingParams(temperature=0, max_tokens=21),
    )
    output = outputs[0]
    print(f"prompt_tokens={len(output.prompt_token_ids)}")
    print(f"generated_tokens={len(output.outputs[0].token_ids)}")
    print(f"output={output.outputs[0].text!r}")


if __name__ == "__main__":
    main()
