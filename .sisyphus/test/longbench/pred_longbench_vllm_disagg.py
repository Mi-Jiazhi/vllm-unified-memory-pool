"""
LongBench prediction script using disaggregated vLLM serving.

This variant keeps the LongBench prompt-building / post-processing logic,
but sends each request to an OpenAI-compatible vLLM proxy endpoint so the
actual generation can run through a prefill/decode disaggregated deployment.
"""

import json
import os
import random
import sys
import asyncio
from pathlib import Path
from urllib import error as urllib_error
from urllib import request as urllib_request

import aiohttp
import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, GenerationConfig

from vllm.utils.argparse_utils import FlexibleArgumentParser

# Add repo-local paths so model-side imports stay consistent with the
# existing LongBench scripts.
_REPO_ROOT = Path(__file__).resolve().parents[3]
for _path in (
    _REPO_ROOT,
    _REPO_ROOT / "Lserve" / "omniserve",
    _REPO_ROOT / "lserve-kernels",
):
    _path_str = str(_path)
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)


def load_longbench_data(data_dir, dataset):
    """Load a LongBench dataset from a local JSONL file."""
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
    """Wrap the prompt with the model-specific chat template when needed."""
    del tokenizer
    if "llama-2" in model_name:
        prompt = f"[INST]{prompt}[/INST]"
    return prompt


def post_process(response, model_name):
    """Strip model-specific artifacts from the raw generated text."""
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
    """Seed all local RNGs for reproducible prompt ordering and truncation."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


MIN_PROMPT_TOKENS = 2048
AIOHTTP_TIMEOUT = aiohttp.ClientTimeout(total=6 * 60 * 60)


def build_prompts(
    data,
    tokenizer,
    prompt_format,
    max_length,
    dataset,
    base_model_name,
    min_prompt_tokens,
):
    """Build and middle-truncate LongBench prompts for one dataset."""
    no_chat_datasets = ["trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"]

    prompts = []
    kept_indices = []
    skipped = 0
    for idx, json_obj in enumerate(tqdm(data, desc=f"Building prompts for {dataset}")):
        prompt = prompt_format.format(**json_obj)

        tokenized_prompt = tokenizer(
            prompt, truncation=False, return_tensors="pt"
        ).input_ids[0]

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

        if final_len < min_prompt_tokens:
            skipped += 1
            continue

        if dataset not in no_chat_datasets:
            prompt = build_chat(tokenizer, prompt, base_model_name)

        prompts.append(prompt)
        kept_indices.append(idx)

    if skipped > 0:
        print(
            f"WARNING: Skipped {skipped}/{len(data)} samples with "
            f"< {min_prompt_tokens} tokens."
        )

    if prompts:
        first_toks = tokenizer(
            prompts[0], truncation=False, return_tensors="pt"
        ).input_ids[0]
        print(f"\n[DEBUG] build_prompts — total kept: {len(prompts)}, skipped: {skipped}")
        print(f"[DEBUG] First prompt token count: {len(first_toks)}")
        print(f"[DEBUG] First prompt (first 500 chars):\n{prompts[0][:500]}")
        print(f"[DEBUG] First prompt (last 200 chars):\n{prompts[0][-200:]}\n")

    return prompts, kept_indices


def _decode_length_overrides(max_gen_length, eos_token_ids):
    """Return (max_tokens, extra_payload) for request sampling params.

    Default: honor EOS via ``stop_token_ids`` (normal LongBench scoring).
    When ``LONGBENCH_FORCE_MAX_TOKENS=N`` is set, force EVERY request to decode
    exactly N tokens -- ignore EOS, ``min_tokens=N``, no stop ids. This is a
    profiling knob to build a steady high decode batch (LongBench short-answer
    tasks otherwise hit EOS in ~20 tokens, so requests leave decode before the
    batch can fill). Leave unset for normal accuracy runs.
    """
    force = os.environ.get("LONGBENCH_FORCE_MAX_TOKENS")
    if not force:
        return max_gen_length, {"stop_token_ids": eos_token_ids}
    n = int(force)
    # NOTE: no min_tokens -- in disagg P/D the proxy issues the prefill leg with
    # max_tokens=1, and min_tokens=n would fail its sampling-param check
    # (min_tokens must be <= max_tokens). ignore_eos + max_tokens=n already makes
    # the decode leg run the full n steps.
    return n, {"ignore_eos": True, "stop_token_ids": []}


async def send_completion_request(
    session,
    api_base_url,
    model,
    prompt,
    max_gen_length,
    eos_token_ids,
    timeout,
):
    """Send one OpenAI-compatible completion request to the disagg proxy."""
    max_tokens, sampling_overrides = _decode_length_overrides(
        max_gen_length, eos_token_ids,
    )
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        # Keep disagg serving aligned with local LLM.generate() sampling params.
        "skip_special_tokens": True,
        "spaces_between_special_tokens": True,
        **sampling_overrides,
    }
    request_timeout = aiohttp.ClientTimeout(total=timeout)

    try:
        async with session.post(
            url=f"{api_base_url.rstrip('/')}/v1/completions",
            json=payload,
            timeout=request_timeout,
        ) as resp:
            response_body = await resp.text()
            if resp.status >= 400:
                raise RuntimeError(
                    f"Completion request failed with HTTP {resp.status}: "
                    f"{response_body}"
                )
    except aiohttp.ClientError as exc:
        raise RuntimeError(
            f"Completion request failed for {api_base_url}: {exc}"
        ) from exc

    response_json = json.loads(response_body)
    if "error" in response_json:
        raise RuntimeError(f"Completion API returned error: {response_json['error']}")
    choices = response_json.get("choices", [])
    if not choices:
        raise RuntimeError(f"No choices returned from completion API: {response_json}")
    return choices[0].get("text", "")


def _build_completion_payload(model, prompt, max_gen_length, eos_token_ids):
    """Build the OpenAI-compatible completion request payload."""
    max_tokens, sampling_overrides = _decode_length_overrides(
        max_gen_length, eos_token_ids,
    )
    return {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        # Keep disagg serving aligned with local LLM.generate() sampling params.
        "skip_special_tokens": True,
        "spaces_between_special_tokens": True,
        **sampling_overrides,
    }


def send_completion_request_sync(
    api_base_url,
    model,
    prompt,
    max_gen_length,
    eos_token_ids,
    timeout,
):
    """Send one completion request synchronously and wait for the full response."""
    payload = _build_completion_payload(
        model=model,
        prompt=prompt,
        max_gen_length=max_gen_length,
        eos_token_ids=eos_token_ids,
    )
    body = json.dumps(payload).encode("utf-8")
    req = urllib_request.Request(
        url=f"{api_base_url.rstrip('/')}/v1/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib_request.urlopen(req, timeout=timeout) as resp:
            response_body = resp.read().decode("utf-8")
    except urllib_error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Completion request failed with HTTP {exc.code}: {error_body}"
        ) from exc
    except urllib_error.URLError as exc:
        raise RuntimeError(
            f"Completion request failed for {api_base_url}: {exc}"
        ) from exc

    response_json = json.loads(response_body)
    if "error" in response_json:
        raise RuntimeError(f"Completion API returned error: {response_json['error']}")
    choices = response_json.get("choices", [])
    if not choices:
        raise RuntimeError(f"No choices returned from completion API: {response_json}")
    return choices[0].get("text", "")


async def infer_one_prompt(
    session,
    semaphore,
    api_base_url,
    model,
    prompt,
    max_gen_length,
    eos_token_ids,
    timeout,
    index,
):
    """Send one prompt asynchronously and return its original index with text."""
    async with semaphore:
        raw_text = await send_completion_request(
            session=session,
            api_base_url=api_base_url,
            model=model,
            prompt=prompt,
            max_gen_length=max_gen_length,
            eos_token_ids=eos_token_ids,
            timeout=timeout,
        )
    return index, raw_text


async def run_inference_async(
    api_base_url,
    model,
    prompts,
    max_gen_length,
    eos_token_ids,
    timeout,
    client_concurrency,
):
    """Run inference asynchronously through the disagg proxy."""
    if not prompts:
        return []

    results = [None] * len(prompts)
    max_workers = min(client_concurrency, len(prompts))
    print(
        f"Using client concurrency={max_workers} for {len(prompts)} completion requests."
    )
    semaphore = asyncio.Semaphore(max_workers)

    async with aiohttp.ClientSession(timeout=AIOHTTP_TIMEOUT) as session:
        tasks = [
            asyncio.create_task(
                infer_one_prompt(
                    session=session,
                    semaphore=semaphore,
                    api_base_url=api_base_url,
                    model=model,
                    prompt=prompt,
                    max_gen_length=max_gen_length,
                    eos_token_ids=eos_token_ids,
                    timeout=timeout,
                    index=i,
                )
            )
            for i, prompt in enumerate(prompts)
        ]

        for task in tqdm(
            asyncio.as_completed(tasks),
            total=len(tasks),
            desc="Generating via disagg proxy",
        ):
            index, raw_text = await task
            if index < 3:
                print(
                    f"\n[DEBUG] run_inference — sample {index} raw output "
                    f"({len(raw_text)} chars): {raw_text!r}"
                )
            results[index] = raw_text

    return results


def run_inference_sync(
    api_base_url,
    model,
    prompts,
    max_gen_length,
    eos_token_ids,
    timeout,
):
    """Run inference with one blocking request at a time."""
    results = []
    print(
        f"Using synchronous client mode for {len(prompts)} completion requests."
    )
    for index, prompt in enumerate(tqdm(prompts, desc="Generating synchronously")):
        raw_text = send_completion_request_sync(
            api_base_url=api_base_url,
            model=model,
            prompt=prompt,
            max_gen_length=max_gen_length,
            eos_token_ids=eos_token_ids,
            timeout=timeout,
        )
        if index < 3:
            print(
                f"\n[DEBUG] run_inference_sync — sample {index} raw output "
                f"({len(raw_text)} chars): {raw_text!r}"
            )
        results.append(raw_text)
    return results


def run_inference(
    api_base_url,
    model,
    prompts,
    max_gen_length,
    eos_token_ids,
    timeout,
    client_concurrency,
    sync_requests,
):
    """Run inference through the disagg proxy using sync or async client mode."""
    if sync_requests:
        return run_inference_sync(
            api_base_url=api_base_url,
            model=model,
            prompts=prompts,
            max_gen_length=max_gen_length,
            eos_token_ids=eos_token_ids,
            timeout=timeout,
        )

    return asyncio.run(
        run_inference_async(
            api_base_url=api_base_url,
            model=model,
            prompts=prompts,
            max_gen_length=max_gen_length,
            eos_token_ids=eos_token_ids,
            timeout=timeout,
            client_concurrency=client_concurrency,
        )
    )


def get_predictions(
    api_base_url,
    model,
    eos_token_ids,
    tokenizer,
    data,
    max_length,
    max_gen,
    prompt_format,
    dataset,
    base_model_name,
    timeout,
    client_concurrency,
    sync_requests,
    min_prompt_tokens,
):
    """Build prompts, call the disagg proxy, and format predictions."""
    prompts, kept_indices = build_prompts(
        data,
        tokenizer,
        prompt_format,
        max_length,
        dataset,
        base_model_name,
        min_prompt_tokens,
    )

    outputs = run_inference(
        api_base_url,
        model,
        prompts,
        max_gen,
        eos_token_ids,
        timeout,
        client_concurrency,
        sync_requests,
    )

    preds = []
    for i, idx in enumerate(kept_indices):
        json_obj = data[idx]
        pred = outputs[i].replace("<|eot_id|>", "")
        pred = post_process(pred, base_model_name)
        preds.append(
            {
                "pred": pred,
                "answers": json_obj["answers"],
                "all_classes": json_obj["all_classes"],
                "length": json_obj["length"],
            }
        )

    return preds


def parse_args():
    """Parse LongBench and disagg-proxy-specific command-line arguments."""
    parser = FlexibleArgumentParser(
        description="LongBench prediction using vLLM disaggregated serving"
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Model id served by the vLLM prefill/decode instances.",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        required=True,
        help="Base model key in model2maxlen.json.",
    )
    parser.add_argument(
        "--task",
        type=str,
        required=True,
        help="LongBench task name(s), '+' separated.",
    )
    parser.add_argument(
        "--model-name-suffix",
        type=str,
        default="vllm_disagg",
        help="Suffix for output filenames.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./pred",
        help="Root output directory for predictions.",
    )
    parser.add_argument(
        "--config-dir",
        type=str,
        default="./config",
        help="Directory containing LongBench config JSON files.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        required=True,
        help="Directory containing LongBench JSONL files.",
    )
    parser.add_argument(
        "--data-fraction",
        type=float,
        default=1.0,
        help="Fraction of each dataset to evaluate.",
    )
    parser.add_argument(
        "--repeat-first-input",
        action="store_true",
        help=(
            "After data-fraction slicing, repeat the first LongBench sample for "
            "the same number of requests."
        ),
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=None,
        help="Optional cap for the prompt length budget.",
    )
    parser.add_argument(
        "--min-prompt-tokens",
        type=int,
        default=MIN_PROMPT_TOKENS,
        help="Skip LongBench samples shorter than this prompt token count.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--api-base-url",
        type=str,
        required=True,
        help="Base URL of the disaggregated proxy, e.g. http://127.0.0.1:8000.",
    )
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=3600.0,
        help="Per-request timeout in seconds for completion API calls.",
    )
    parser.add_argument(
        "--client-concurrency",
        type=int,
        default=6,
        help=(
            "Number of concurrent client-side completion requests to issue. "
            "Set >1 to let the vLLM server dynamically batch overlapping requests."
        ),
    )
    parser.add_argument(
        "--overwrite-existing",
        action="store_true",
        help="Regenerate prediction files even when an output JSONL already exists.",
    )
    parser.add_argument(
        "--sync-requests",
        action="store_true",
        help="Send one blocking completion request at a time instead of using aiohttp.",
    )
    parser.add_argument(
        "-e",
        action="store_true",
        help="Run on all LongBench-E datasets.",
    )
    return parser.parse_args()


def main():
    """Run LongBench prediction through a disaggregated vLLM proxy."""
    args = parse_args()
    seed_everything(args.seed)

    if args.client_concurrency < 1:
        raise ValueError("--client-concurrency must be >= 1.")

    with open(os.path.join(args.config_dir, "model2maxlen.json"), "r") as f:
        model2maxlen = json.load(f)
    with open(os.path.join(args.config_dir, "dataset2prompt.json"), "r") as f:
        dataset2prompt = json.load(f)
    with open(os.path.join(args.config_dir, "dataset2maxlen.json"), "r") as f:
        dataset2maxlen = json.load(f)

    if args.base_model not in model2maxlen:
        raise ValueError(
            f"Model '{args.base_model}' not found in model2maxlen.json. "
            f"Available: {list(model2maxlen.keys())}"
        )

    max_length = model2maxlen[args.base_model]
    if args.max_model_len is not None:
        max_length = min(max_length, args.max_model_len)

    if args.e:
        datasets = [
            "qasper",
            "multifieldqa_en",
            "hotpotqa",
            "2wikimqa",
            "gov_report",
            "multi_news",
            "trec",
            "triviaqa",
            "samsum",
            "passage_count",
            "passage_retrieval_en",
            "lcc",
            "repobench-p",
        ]
    else:
        datasets = args.task.split("+")

    print(f"Tasks to evaluate: {datasets}")
    print(f"Disagg proxy: {args.api_base_url}")
    print(f"Client concurrency: {args.client_concurrency}")
    print(f"Sync requests: {args.sync_requests}")
    print(f"Repeat first input: {args.repeat_first_input}")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=True, use_fast=False
    )
    generation_config = GenerationConfig.from_pretrained(args.model)
    eos_token_ids = generation_config.eos_token_id
    if not isinstance(eos_token_ids, list):
        eos_token_ids = [eos_token_ids]

    print(f"eos_token_ids: {eos_token_ids}")

    model_output_dir = os.path.join(args.output_dir, args.base_model)
    os.makedirs(model_output_dir, exist_ok=True)

    for dataset in datasets:
        out_path = os.path.join(
            model_output_dir, f"{dataset}-{args.model_name_suffix}.jsonl"
        )

        if os.path.exists(out_path) and not args.overwrite_existing:
            print(f"{out_path} already exists, skipping...")
            continue
        if os.path.exists(out_path):
            print(f"{out_path} already exists, overwriting...")

        if dataset not in dataset2prompt or dataset not in dataset2maxlen:
            print(f"WARNING: Dataset '{dataset}' missing config, skipping...")
            continue

        print(f"\n{'=' * 60}")
        print(f"Running prediction for: {dataset}")
        print(f"Output: {out_path}")
        print(f"{'=' * 60}")

        data = load_longbench_data(args.data_dir, dataset)
        if args.data_fraction < 1.0:
            n_samples = max(1, int(len(data) * args.data_fraction))
            print(
                f"  [data-fraction={args.data_fraction}] Using {n_samples}/{len(data)} samples"
            )
            data = data[:n_samples]
        if args.repeat_first_input:
            if not data:
                raise ValueError(f"Dataset '{dataset}' is empty; cannot repeat first input.")
            repeat_count = len(data)
            data = [data[0] for _ in range(repeat_count)]
            print(
                "  [repeat-first-input] Reusing the first LongBench sample for "
                f"{repeat_count} requests"
            )

        prompt_format = dataset2prompt[dataset]
        max_gen = dataset2maxlen[dataset]
        # Profiling knob: when forcing a fixed decode length, use it here too so
        # the prompt is truncated to leave room (prompt_max_len = max_length -
        # max_gen). Otherwise the prompt fills max_model_len and the forced
        # generation stops at the context limit after only a few tokens.
        _force_gen = os.environ.get("LONGBENCH_FORCE_MAX_TOKENS")
        if _force_gen:
            max_gen = int(_force_gen)
        prompt_max_len = max_length - max_gen

        preds = get_predictions(
            api_base_url=args.api_base_url,
            model=args.model,
            eos_token_ids=eos_token_ids,
            tokenizer=tokenizer,
            data=data,
            max_length=prompt_max_len,
            max_gen=max_gen,
            prompt_format=prompt_format,
            dataset=dataset,
            base_model_name=args.base_model,
            timeout=args.request_timeout,
            client_concurrency=args.client_concurrency,
            sync_requests=args.sync_requests,
            min_prompt_tokens=args.min_prompt_tokens,
        )

        with open(out_path, "w", encoding="utf-8") as f:
            for pred in preds:
                json.dump(pred, f, ensure_ascii=False)
                f.write("\n")

        print(f"Wrote {len(preds)} predictions to {out_path}")

    print(f"\nAll tasks complete. Predictions saved to {args.output_dir}")


if __name__ == "__main__":
    main()
