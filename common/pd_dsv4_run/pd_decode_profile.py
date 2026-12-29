# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PD-disaggregation DECODE-instance profiling for DeepSeek-V4-Flash-FP8 (TP=4).

DeepSeek V4 is a hybrid model: its sparse-MLA compressor needs a dedicated
state-cache KV group with block_size=8 (the CuTeDSL kernel hard-requires it).
That group only exists when the hybrid KV-cache manager is ON. Disk-handoff
connectors (ExampleConnector) do NOT support HMA, so --kv-transfer-config turns
the hybrid manager OFF and the sparse-MLA kernel then rejects the collapsed
block_size=256 layout.

DecodeBenchConnector is purpose-built for exactly this: it supports HMA (keeps
the hybrid manager on, so block_size=8 works) and fills the KV cache with dummy
values to EMULATE prefill KV received in a PD-disagg setup. So this single
instance behaves as the decode side of a PD split, running pure decode steps.

Run on GPUs 4-7 (TP=4). No DeepGEMM anywhere.
"""

import os

from vllm import LLM, SamplingParams
from vllm.config import KVTransferConfig
from vllm.config.profiler import ProfilerConfig

MODEL = "sgl-project/DeepSeek-V4-Flash-FP8"
TRACE_DIR = os.path.abspath("pd_dsv4_run/decode_trace")


def main():
    os.makedirs(TRACE_DIR, exist_ok=True)

    # Long prompt => DecodeBenchConnector reports a large external-KV length and
    # fills those blocks with dummy KV, emulating a prefilled context. Generation
    # then runs as pure decode steps against that "received" KV.
    prompt = "The quick brown fox jumps over the lazy dog. " * 200
    prompts = [prompt, prompt, prompt, prompt]
    sampling_params = SamplingParams(temperature=0, max_tokens=32)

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
        max_model_len=8192,
        # avoid LServe misclassification: EngineArgs default 4096 != detector 0
        dynamic_sparse_token_budget=0,
        kv_transfer_config=KVTransferConfig(
            kv_connector="DecodeBenchConnector",
            kv_role="kv_both",
            kv_connector_extra_config={"fill_mean": 0.015, "fill_std": 0.0},
        ),
        # torch.profiler on each TP worker: skip 1, discard 1 warmup, record 5.
        profiler_config=ProfilerConfig(
            profiler="torch",
            torch_profiler_dir=TRACE_DIR,
            wait_iterations=1,
            warmup_iterations=1,
            active_iterations=5,
            max_iterations=5,
        ),
    )

    llm.start_profile()
    outputs = llm.generate(prompts, sampling_params)
    llm.stop_profile()

    print("=" * 40)
    for o in outputs:
        print(f"Output: {o.outputs[0].text!r}")
    print(f"Traces written to: {TRACE_DIR}")


if __name__ == "__main__":
    main()
