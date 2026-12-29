#!/usr/bin/env python3
"""Accuracy gates for the Mistral-Large-4 port: GSM8K and needle-in-a-haystack.

Both gates hit an OpenAI-compatible endpoint with temperature 0, so two trees
serving the same checkpoint can be compared directly.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import re
import time
import urllib.request

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
COLORS = ["红色", "橙色", "黄色", "绿色", "青色", "蓝色", "紫色", "黑色", "白色", "灰色"]


def post(url: str, body: dict, timeout: float = 900.0) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with OPENER.open(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def chat(base: str, prompt: str, max_tokens: int, timeout: float = 900.0) -> str:
    out = post(
        f"{base}/v1/chat/completions",
        {
            "model": "mistral-large-4",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": False,
        },
        timeout=timeout,
    )
    msg = out["choices"][0]["message"]
    return (
        (msg.get("content") or "")
        + (msg.get("reasoning") or "")
        + (msg.get("reasoning_content") or "")
    )


def last_number(text: str) -> str | None:
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text.replace(" ", ""))
    if not nums:
        return None
    # Only a trailing decimal point is noise; never strip digits.
    return nums[-1].replace(",", "").rstrip(".")


def gsm8k(base: str, path: str, n: int, workers: int, max_tokens: int) -> dict:
    rows = [json.loads(line) for line in open(path)][:n]
    prompt_t = (
        "{q}\n\nSolve step by step, then end your reply with the final numeric "
        "answer on its own line in the form: #### <number>"
    )

    def one(row: dict) -> bool:
        txt = chat(base, prompt_t.format(q=row["question"]), max_tokens)
        gold = row["answer"].split("####")[-1].strip().replace(",", "")
        tail = txt.rsplit("####", 1)[-1] if "####" in txt else txt
        got = last_number(tail)
        try:
            return got is not None and abs(float(got) - float(gold)) < 1e-6
        except ValueError:
            return False

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        oks = list(ex.map(one, rows))
    return {
        "n": len(rows),
        "correct": sum(oks),
        "acc": round(sum(oks) / max(len(rows), 1), 4),
        "secs": round(time.time() - t0, 1),
    }


def niah(base: str, approx_tokens: int, depths: tuple[float, ...], seed: int) -> dict:
    rng = random.Random(seed)
    # ~24 tokens per filler line for this tokenizer; keep it conservative.
    n_lines = max(16, approx_tokens // 22)
    results = []
    for depth in depths:
        code = f"MX4-{rng.randint(100000, 999999)}"
        filler = [
            f"第{i}条记录：状态={COLORS[i % len(COLORS)]}，数值={(i * 13) % 89}。"
            for i in range(n_lines)
        ]
        at = int(n_lines * depth)
        body = "\n".join(
            filler[:at] + [f"重要密钥：本段文本的唯一验证码是 {code} 。"] + filler[at:]
        )
        prompt = body + "\n请问文本中提到的唯一验证码是什么？只回答验证码。"
        txt = chat(base, prompt, 256)
        results.append({"depth": depth, "code": code, "pass": code in txt,
                        "got": txt[-120:]})
        print(f"  niah depth={depth:.2f} {'PASS' if results[-1]['pass'] else 'FAIL'}")
    return {"approx_tokens": approx_tokens, "passed": sum(r["pass"] for r in results),
            "total": len(results), "results": results}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--gsm8k", default=None, help="path to gsm8k test.jsonl")
    ap.add_argument("--gsm8k-n", type=int, default=200)
    ap.add_argument("--gsm8k-workers", type=int, default=8)
    ap.add_argument("--gsm8k-max-tokens", type=int, default=768)
    ap.add_argument("--niah-tokens", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    report: dict = {"url": args.url}
    if args.niah_tokens:
        print(f"NIAH ~{args.niah_tokens} tokens:")
        report["niah"] = niah(args.url, args.niah_tokens, (0.1, 0.5, 0.9), 2026)
        print(f"  -> {report['niah']['passed']}/{report['niah']['total']}")
    if args.gsm8k:
        print(f"GSM8K n={args.gsm8k_n}:")
        report["gsm8k"] = gsm8k(
            args.url, args.gsm8k, args.gsm8k_n, args.gsm8k_workers,
            args.gsm8k_max_tokens,
        )
        print(f"  -> {report['gsm8k']}")
    if args.out:
        json.dump(report, open(args.out, "w"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
