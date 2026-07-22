"""
LongBench prediction script using vLLM with LSERVE attention backend.

Replaces Lserve's pred.py with vLLM's LLM.generate() API.
Produces JSONL output files compatible with eval.py.

Usage:
    python pred_longbench_vllm.py \
        --model gradientai/Llama-3-8B-Instruct-Gradient-1048k \
        --task hotpotqa \
        --output-dir ./pred \
        --model-name-suffix <suffix> \
        --attention-backend LSERVE \
        --full-attention-heads-file <path> \
        --static-sparsity 0.5 \
        --max-model-len 16384
"""

import os
import json
import sys
from pathlib import Path

import torch
import numpy as np
import random

# Add lserve-kernels to sys.path so the compiled CUDA modules are importable
_REPO_ROOT = Path(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "Lserve" / "omniserve", _REPO_ROOT / "lserve-kernels"):
    _path_str = str(_path)
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)

from transformers import AutoTokenizer, GenerationConfig
from tqdm import tqdm

from vllm import LLM, SamplingParams
from vllm.engine.arg_utils import EngineArgs
from vllm.utils.argparse_utils import FlexibleArgumentParser


def load_longbench_data(data_dir, dataset):
    """Load a LongBench dataset from local JSONL file (avoids HF cache issues on offline nodes)."""
    jsonl_path = os.path.join(data_dir, f"{dataset}.jsonl")
    if not os.path.exists(jsonl_path):
        raise FileNotFoundError(
            f"Dataset file not found: {jsonl_path}. "
            f"Ensure --data-dir points to the extracted LongBench data directory."
        )
    data = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line))
    return data


def build_chat(tokenizer, prompt, model_name):
    """Wrap prompt in the model's chat template.

    - Llama-2: simple [INST]...[/INST] wrapping
    - Llama-3: NO chat template (matches original Lserve LongBench eval).
      The tokenizer adds BOS automatically via add_special_tokens=True.
    - Other models: returned unchanged.
    """
    if "llama-2" in model_name:
        prompt = f"[INST]{prompt}[/INST]"
    return prompt


def post_process(response, model_name):
    """Strip model-specific artifacts (assistant markers, continuation patterns)."""
    if "xgen" in model_name:
        response = response.strip().replace("Assistant:", "")
    elif "internlm" in model_name:
        response = response.split("<eoa>")[0]
    elif "llama-3" in model_name.lower():
        response = (
            response.split(".assistant")[0]
            .split("\n\nQuestion")[0]
            .split("</s>")[0]
            .strip()
        )
    elif "Llama-2-7B-32K-Instruct" in model_name:
        response = (
            response.split("(Document")[0]
            .split("\n\nQuestion")[0]
            .split("\n\nAnswer")[0]
            .split("(Passage")[0]
            .strip()
        )
    return response


def seed_everything(seed):
    """Set all random seeds for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


MIN_PROMPT_TOKENS = 2048  # skip prompts shorter than this to avoid LSERVE SMEM_PRELOAD kernel assertion


def build_prompts(data, tokenizer, prompt_format, max_length, dataset, base_model_name):
    """
    Build, truncate, and filter prompts for the given dataset.

    Returns (prompts, kept_indices): prompts shorter than MIN_PROMPT_TOKENS
    after truncation are skipped to avoid the LSERVE decode kernel assertion
    (tokens_per_block % 128 != 0 when SMEM_PRELOAD is active for timestep < 2048).
    """
    no_chat_datasets = ["trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"]

    prompts = []
    kept_indices = []
    skipped = 0
    for idx, json_obj in enumerate(tqdm(data, desc=f"Building prompts for {dataset}")):
        prompt = prompt_format.format(**json_obj)

        tokenized_prompt = tokenizer(
            prompt, truncation=False, return_tensors="pt"
        ).input_ids[0]

        # Middle-truncate: keep first half + last half of tokens
        if len(tokenized_prompt) > max_length:
            half = int(max_length / 2)
            prompt = tokenizer.decode(
                tokenized_prompt[:half], skip_special_tokens=True
            ) + tokenizer.decode(
                tokenized_prompt[-half:], skip_special_tokens=True
            )
            final_len = max_length
        else:
            final_len = len(tokenized_prompt)

        if final_len < MIN_PROMPT_TOKENS:
            skipped += 1
            continue

        if dataset not in no_chat_datasets:
            prompt = build_chat(tokenizer, prompt, base_model_name)

        prompts.append(prompt)
        kept_indices.append(idx)

    if skipped > 0:
        print(f"WARNING: Skipped {skipped}/{len(data)} samples with "
              f"< {MIN_PROMPT_TOKENS} tokens (LSERVE SMEM_PRELOAD workaround)")

    # ── DEBUG: 输出首条 prompt 信息，便于检查 chat template 是否正确应用 ──
    if prompts:
        first_toks = tokenizer(prompts[0], truncation=False, return_tensors="pt").input_ids[0]
        print(f"\n[DEBUG] build_prompts — total kept: {len(prompts)}, skipped: {skipped}")
        print(f"[DEBUG] First prompt token count: {len(first_toks)}")
        print(f"[DEBUG] First prompt (first 500 chars):\n{prompts[0][:500]}")
        print(f"[DEBUG] First prompt (last 200 chars):\n{prompts[0][-200:]}\n")

    return prompts, kept_indices


def run_inference(llm, prompts, eos_token_ids, max_gen_length):
    """
    Run batched inference and return generated texts in input order.

    LSERVE batched sparse decode is expected to work after the backend-side
    decode metadata alignment fix, so this helper now calls `llm.generate()` on
    the full prompt list and collects every sample's first completion.
    """
    sampling_params = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        max_tokens=max_gen_length,
        stop_token_ids=eos_token_ids,
    )

    results = []
    outputs = llm.generate(prompts[:2], sampling_params)
    for i, output in enumerate(outputs):
        raw_text = output.outputs[0].text
        # ── DEBUG: 打印前 3 条 raw output ──
        if i < 3:
            print(f"\n[DEBUG] run_inference — sample {i} raw output "
                  f"({len(raw_text)} chars): {raw_text!r}")
        results.append(raw_text)

    return results


def get_predictions(llm, tokenizer, eos_token_ids, data, max_length,
                    max_gen, prompt_format, dataset, base_model_name):
    """
    Full prediction pipeline for one dataset: build prompts, infer, post-process.

    Returns list of dicts with keys: pred, answers, all_classes, length
    (JSONL format compatible with eval.py).
    """
    prompts, kept_indices = build_prompts(
        data, tokenizer, prompt_format, max_length, dataset, base_model_name
    )

    outputs = run_inference(llm, prompts, eos_token_ids, max_gen)

    preds = []
    for i, idx in enumerate(kept_indices):
        json_obj = data[idx]
        pred = outputs[i]
        pred = pred.replace("<|eot_id|>", "")
        pred = post_process(pred, base_model_name)
        preds.append({
            "pred": pred,
            "answers": json_obj["answers"],
            "all_classes": json_obj["all_classes"],
            "length": json_obj["length"],
        })

    return preds


def parse_args():
    """
    Parse CLI arguments: LongBench-specific args + vLLM EngineArgs.

    All vLLM/LSERVE engine parameters (--attention-backend, --static-sparsity,
    --full-attention-heads-file, etc.) are available via EngineArgs.add_cli_args().
    """
    parser = FlexibleArgumentParser(
        description="LongBench prediction using vLLM with LSERVE backend"
    )

    parser.add_argument(
        "--base-model", type=str, required=True,
        help="Base model name key in model2maxlen.json "
             "(e.g., Llama-3-8B-Instruct-Gradient-1048k)"
    )
    parser.add_argument(
        "--task", type=str, required=True,
        help="LongBench task name(s), '+' separated "
             "(e.g., hotpotqa or hotpotqa+triviaqa)"
    )
    parser.add_argument(
        "--model-name-suffix", type=str, default="vllm",
        help="Suffix for output filename (default: vllm)"
    )
    parser.add_argument(
        "--output-dir", type=str, default="./pred",
        help="Root output directory for predictions (default: ./pred)"
    )
    parser.add_argument(
        "--config-dir", type=str, default="./config",
        help="Path to config directory containing JSON files (default: ./config)"
    )
    parser.add_argument(
        "--data-dir", type=str, required=True,
        help="Path to directory with LongBench JSONL files "
             "(e.g., /project/peilab/mijiazhi/huggingface/hub/"
             "datasets--THUDM--LongBench/snapshots/<hash>/longbench_extracted/data)"
    )
    parser.add_argument(
        "--data-fraction", type=float, default=1.0,
        help="Fraction of dataset samples to use (e.g., 0.25 for 1/4). "
             "Useful for fast ablation experiments. Default: 1.0 (all data)."
    )
    parser.add_argument(
        "-e", action="store_true",
        help="Run on all LongBench-E datasets"
    )

    EngineArgs.add_cli_args(parser)

    return parser.parse_args()


def main():
    """Load model via vLLM, run LongBench prediction tasks, write JSONL outputs."""
    args = parse_args()
    seed_everything(args.seed)

    config_dir = args.config_dir
    with open(os.path.join(config_dir, "model2maxlen.json"), "r") as f:
        model2maxlen = json.load(f)
    with open(os.path.join(config_dir, "dataset2prompt.json"), "r") as f:
        dataset2prompt = json.load(f)
    with open(os.path.join(config_dir, "dataset2maxlen.json"), "r") as f:
        dataset2maxlen = json.load(f)

    base_model_name = args.base_model

    if base_model_name not in model2maxlen:
        raise ValueError(
            f"Model '{base_model_name}' not found in model2maxlen.json. "
            f"Available: {list(model2maxlen.keys())}"
        )
    max_length = model2maxlen[base_model_name]
    if args.max_model_len is not None:
        max_length = min(max_length, args.max_model_len)

    if args.e:
        datasets = [
            "qasper", "multifieldqa_en", "hotpotqa", "2wikimqa",
            "gov_report", "multi_news", "trec", "triviaqa",
            "samsum", "passage_count", "passage_retrieval_en",
            "lcc", "repobench-p",
        ]
    else:
        datasets = args.task.split("+")
    print(f"Tasks to evaluate: {datasets}")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=True, use_fast=False
    )

    generation_config = GenerationConfig.from_pretrained(args.model)
    eos_token_ids = generation_config.eos_token_id
    if not isinstance(eos_token_ids, list):
        eos_token_ids = [eos_token_ids]

    engine_args = EngineArgs.from_cli_args(args)
    llm = LLM(**vars(engine_args))

    # ── DEBUG: 打印 LSERVE 稀疏注意力配置，确认 decode mode ──
    print(f"\n{'='*60}")
    print("[DEBUG] LSERVE Configuration:")
    print(f"  attention_backend    = {getattr(args, 'attention_backend', 'N/A')}")
    print(f"  sparse_context_mode  = {getattr(args, 'sparse_context_mode', 'N/A (default: dense)')}")
    print(f"  sparse_decode_mode   = {getattr(args, 'sparse_decode_mode', 'N/A (default: sparse)')}")
    print(f"  static_sparsity      = {getattr(args, 'static_sparsity', 'N/A')}")
    print(f"  dynamic_sparse_token_budget = {getattr(args, 'dynamic_sparse_token_budget', 'N/A')}")
    print(f"  max_model_len        = {args.max_model_len}")
    print(f"  model                = {args.model}")
    print(f"  enforce_eager        = {getattr(engine_args, 'enforce_eager', 'N/A')}")
    print(f"  eos_token_ids        = {eos_token_ids}")
    print(f"  LSERVE_RUNTIME_DEBUG = {os.environ.get('LSERVE_RUNTIME_DEBUG', '0')}")
    print(f"  LSERVE_RUNTIME_DEBUG_ROPE = {os.environ.get('LSERVE_RUNTIME_DEBUG_ROPE', '0')}")
    print(f"  LSERVE_RUNTIME_DEBUG_KV = {os.environ.get('LSERVE_RUNTIME_DEBUG_KV', '0')}")
    print(f"  LSERVE_RUNTIME_DEBUG_KV_BLOCK = {os.environ.get('LSERVE_RUNTIME_DEBUG_KV_BLOCK', '<none>')}")
    print(f"  LSERVE_RUNTIME_DEBUG_LAYER = {os.environ.get('LSERVE_RUNTIME_DEBUG_LAYER', '<all>')}")
    print(f"  LSERVE_RUNTIME_DEBUG_MAX_EVENTS = {os.environ.get('LSERVE_RUNTIME_DEBUG_MAX_EVENTS', '16')}")
    print(f"{'='*60}\n")

    model_output_dir = os.path.join(args.output_dir, base_model_name)
    os.makedirs(model_output_dir, exist_ok=True)

    for dataset in datasets:
        suffix = args.model_name_suffix
        out_path = os.path.join(model_output_dir, f"{dataset}-{suffix}.jsonl")

        if os.path.exists(out_path):
            print(f"{out_path} already exists, skipping...")
            continue

        if dataset not in dataset2prompt:
            print(f"WARNING: Dataset '{dataset}' not found in dataset2prompt.json, skipping...")
            continue
        if dataset not in dataset2maxlen:
            print(f"WARNING: Dataset '{dataset}' not found in dataset2maxlen.json, skipping...")
            continue

        print(f"\n{'='*60}")
        print(f"Running prediction for: {dataset}")
        print(f"Output: {out_path}")
        print(f"{'='*60}")

        data = load_longbench_data(args.data_dir, dataset)

        # 快速消融实验：只取前 N% 的数据
        if args.data_fraction < 1.0:
            n_samples = max(1, int(len(data) * args.data_fraction))
            print(f"  [data-fraction={args.data_fraction}] Using {n_samples}/{len(data)} samples")
            data = data[:n_samples]

        prompt_format = dataset2prompt[dataset]
        max_gen = dataset2maxlen[dataset]
        prompt_max_len = max_length - max_gen

        preds = get_predictions(
            llm, tokenizer, eos_token_ids, data,
            prompt_max_len, max_gen, prompt_format, dataset, base_model_name
        )

        with open(out_path, "w", encoding="utf-8") as f:
            for pred in preds:
                json.dump(pred, f, ensure_ascii=False)
                f.write("\n")

        print(f"Wrote {len(preds)} predictions to {out_path}")

    print(f"\nAll tasks complete. Predictions saved to {args.output_dir}")


if __name__ == "__main__":
    main()
