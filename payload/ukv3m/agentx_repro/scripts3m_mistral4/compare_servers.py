#!/usr/bin/env python3
"""Compare greedy decoding of two vLLM servers serving the same checkpoint.

Reports per-prompt token-id equality, the position of the first divergence and
the max |delta| of the top-1 logprob over the common prefix.
"""
from __future__ import annotations

import argparse
import json
import urllib.request

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

PROMPTS = [
    "The capital of France is",
    "Explain in one sentence why the sky appears blue.",
    "用一句话说明什么是梯度下降。",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "List the first 10 prime numbers, separated by commas:",
    "Q: If a train travels 60 km in 45 minutes, what is its speed in km/h?\nA:",
]


def post(url: str, body: dict, timeout: float = 600.0) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with OPENER.open(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def generate(base: str, prompt: str, max_tokens: int) -> tuple[list[int], list[float], str]:
    out = post(
        f"{base}/v1/completions",
        {
            "model": "mistral-large-4",
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "logprobs": 1,
            "return_token_ids": True,
        },
    )
    choice = out["choices"][0]
    ids = choice.get("token_ids") or []
    lps = [
        lp for lp in (choice.get("logprobs") or {}).get("token_logprobs", []) or []
        if lp is not None
    ]
    return ids, lps, choice["text"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="base url of the tree under test")
    ap.add_argument("--b", required=True, help="base url of the reference tree")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rows = []
    for prompt in PROMPTS:
        a_ids, a_lp, a_txt = generate(args.a, prompt, args.max_tokens)
        b_ids, b_lp, b_txt = generate(args.b, prompt, args.max_tokens)
        n = min(len(a_ids), len(b_ids))
        first_diff = next((i for i in range(n) if a_ids[i] != b_ids[i]), None)
        common = first_diff if first_diff is not None else n
        m = min(len(a_lp), len(b_lp), common)
        max_dlp = max((abs(a_lp[i] - b_lp[i]) for i in range(m)), default=0.0)
        rows.append(
            {
                "prompt": prompt[:48],
                "equal": first_diff is None and len(a_ids) == len(b_ids),
                "first_diff": first_diff,
                "n_tokens": n,
                "max_abs_dlogprob": round(max_dlp, 6),
                "a_text": a_txt[:160],
                "b_text": b_txt[:160],
            }
        )
        print(
            f"[{'OK ' if rows[-1]['equal'] else 'DIFF'}] "
            f"first_diff={first_diff} n={n} max|dlogp|={max_dlp:.5f} :: {prompt[:40]!r}"
        )
        if not rows[-1]["equal"]:
            print(f"    A: {a_txt[:120]!r}")
            print(f"    B: {b_txt[:120]!r}")

    n_eq = sum(r["equal"] for r in rows)
    worst = max(r["max_abs_dlogprob"] for r in rows)
    print(f"\nexact-match {n_eq}/{len(rows)}   worst max|dlogprob| = {worst:.6f}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"rows": rows, "exact": n_eq, "total": len(rows)}, f, indent=2)


if __name__ == "__main__":
    main()
