#!/usr/bin/env python3
"""Teacher-forced comparison: same token sequence, compare per-position logprobs.

Divergence in greedy sampling amplifies tiny numeric differences, so this
scores both servers on one fixed sequence instead.
"""
from __future__ import annotations

import argparse
import json
import statistics
import urllib.request

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

TEXTS = [
    "The theory of relativity, developed by Albert Einstein, fundamentally "
    "changed our understanding of space and time. Special relativity shows "
    "that the speed of light is constant for all observers, while general "
    "relativity describes gravity as the curvature of spacetime caused by mass "
    "and energy.",
    "梯度下降是一种一阶优化算法。它通过计算损失函数相对于参数的梯度，"
    "然后沿着梯度的反方向更新参数，从而逐步逼近损失函数的局部极小值。"
    "学习率控制每次更新的步长，过大会震荡，过小会收敛缓慢。",
]


def post(url: str, body: dict, timeout: float = 600.0) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with OPENER.open(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def prompt_logprobs(base: str, text: str) -> list[float]:
    out = post(
        f"{base}/v1/completions",
        {
            "model": "mistral-large-4",
            "prompt": text,
            "max_tokens": 1,
            "temperature": 0.0,
            "prompt_logprobs": 0,
        },
    )
    entries = out["choices"][0]["prompt_logprobs"]
    vals = []
    for e in entries:
        if not e:
            continue
        vals.append(max(v["logprob"] for v in e.values()))
    return vals


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    args = ap.parse_args()
    worst = 0.0
    for i, text in enumerate(TEXTS):
        a = prompt_logprobs(args.a, text)
        b = prompt_logprobs(args.b, text)
        n = min(len(a), len(b))
        diffs = [abs(a[j] - b[j]) for j in range(n)]
        worst = max(worst, max(diffs, default=0.0))
        print(
            f"text{i}: n={n} max|d|={max(diffs, default=0):.6f} "
            f"mean|d|={statistics.fmean(diffs) if diffs else 0:.6f} "
            f"sum_logprob a={sum(a[:n]):.3f} b={sum(b[:n]):.3f}"
        )
    print(f"worst max|dlogprob| = {worst:.6f}")


if __name__ == "__main__":
    main()
