#!/usr/bin/env python
"""Section 4 availability smoke test: DSv4-Flash 1P1D via toy proxy.

Steps (greedy, temperature=0, chat API so the DSv4 chat template applies):
  1. 3 short QA requests.
  2. One ~60K-token needle-in-haystack prompt (ask for a unique code).
  3. Resend the same prompt to exercise prefix reuse.

Usage: smoke.py --model PATH [--base http://127.0.0.1:8192]
"""
import argparse
import json
import time
import urllib.request

FILLER = (
    "The maintenance crew inspected the cooling pumps on schedule and logged "
    "routine readings for the pressure and flow sensors in the west wing. "
)
NEEDLE = ("One unusual detail was recorded only once in the logbook: the backup "
          "access code for the observatory is CRIMSON-4471.")
NEEDLE_Q = ("Question: What is the backup access code for the observatory? "
            "Answer with just the code.")


def post(base, path, payload, timeout=1800):
    req = urllib.request.Request(
        base + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = json.loads(r.read())
    return body, time.time() - t0


def chat(base, model, content, max_tokens, label):
    body, dt = post(base, "/v1/chat/completions", {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": 0,
    })
    msg = body["choices"][0]["message"]
    text = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    usage = body.get("usage", {})
    print(f"[{label}] {dt:.1f}s  in={usage.get('prompt_tokens')} "
          f"out={usage.get('completion_tokens')} "
          f"finish={body['choices'][0].get('finish_reason')}")
    print(f"    answer: {text.strip()[:300]!r}")
    if reasoning:
        print(f"    reasoning: {reasoning.strip()[:200]!r}")
    return text + reasoning


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8192")
    ap.add_argument("--model", required=True)
    ap.add_argument("--target-tokens", type=int, default=60000)
    ap.add_argument("--skip-long", action="store_true")
    args = ap.parse_args()

    print("== step 1: short QA ==")
    for q in [
        "What is the capital of France? Answer with one word.",
        "Name the largest planet in the solar system. One word.",
        "2+3=? Answer with just the number.",
    ]:
        chat(args.base, args.model, q, 64, "short")

    if args.skip_long:
        return
    print("== step 2: ~60K needle prompt ==")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    unit = len(tok.encode(FILLER))
    n_units = (args.target_tokens - 300) // unit
    fill = FILLER * n_units
    pos = len(fill) * 55 // 100
    long_prompt = fill[:pos] + " " + NEEDLE + " " + fill[pos:] + "\n\n" + NEEDLE_Q
    print(f"    prompt tokens ~= {len(tok.encode(long_prompt))}")
    ans1 = chat(args.base, args.model, long_prompt, 256, "long-1")
    print(f"    needle hit: {'CRIMSON-4471' in ans1}")

    print("== step 3: resend same prompt (prefix reuse) ==")
    ans2 = chat(args.base, args.model, long_prompt, 256, "long-2")
    print(f"    needle hit: {'CRIMSON-4471' in ans2}  "
          f"identical: {ans1.strip() == ans2.strip()}")


if __name__ == "__main__":
    main()
