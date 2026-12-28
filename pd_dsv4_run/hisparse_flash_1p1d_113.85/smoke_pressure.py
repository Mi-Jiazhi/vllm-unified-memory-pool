#!/usr/bin/env python
"""Memory-pressure check: N unique ~57K-token needle prompts, then resend #0.

Each prompt uses a different filler sentence and code, so no prefixes are
shared. Under GPU pressure HiSparse should spill to its host pool, and the
resend of prompt 0 can then be served from host.

Usage: smoke_pressure.py --base URL --model PATH [--n 4] [--concurrent]
"""
import argparse
import json
import threading
import time
import urllib.request

SUBJECTS = ["cooling pumps", "boiler valves", "server racks", "solar panels",
            "water filters", "elevator cables", "fire sprinklers", "air ducts"]
CODES = ["CRIMSON-4471", "AZURE-9023", "AMBER-3158", "JADE-6604",
         "ONYX-2287", "IVORY-7712", "COBALT-5539", "SCARLET-8840"]


def make_prompt(tok, i, target_tokens):
    filler = (f"The maintenance crew inspected the {SUBJECTS[i]} on schedule and "
              f"logged routine readings for building section {i}. ")
    needle = (f"One unusual detail was recorded only once in the logbook: the backup "
              f"access code for the observatory is {CODES[i]}.")
    q = ("Question: What is the backup access code for the observatory? "
         "Answer with just the code.")
    n_units = (target_tokens - 300) // len(tok.encode(filler))
    fill = filler * n_units
    pos = len(fill) * (35 + 10 * i) // 100
    return fill[:pos] + " " + needle + " " + fill[pos:] + "\n\n" + q


def chat(base, model, content, max_tokens=256):
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps({"model": model,
                         "messages": [{"role": "user", "content": content}],
                         "max_tokens": max_tokens, "temperature": 0}).encode(),
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        body = json.loads(r.read())
    msg = body["choices"][0]["message"]
    text = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
    return text, time.time() - t0, body["usage"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--target-tokens", type=int, default=57000)
    ap.add_argument("--concurrent", action="store_true")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    prompts = [make_prompt(tok, i, args.target_tokens) for i in range(args.n)]
    results = [None] * args.n

    def run(i):
        results[i] = chat(args.base, args.model, prompts[i])

    t0 = time.time()
    if args.concurrent:
        ths = [threading.Thread(target=run, args=(i,)) for i in range(args.n)]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
    else:
        for i in range(args.n):
            run(i)
    print(f"phase 1 ({'concurrent' if args.concurrent else 'sequential'}) "
          f"{time.time() - t0:.1f}s")
    for i, (text, dt, usage) in enumerate(results):
        print(f"  [{i}] {dt:.1f}s in={usage['prompt_tokens']} "
              f"out={usage['completion_tokens']} hit={CODES[i] in text}")

    text, dt, usage = chat(args.base, args.model, prompts[0])
    print(f"phase 2 resend #0: {dt:.1f}s in={usage['prompt_tokens']} "
          f"out={usage['completion_tokens']} hit={CODES[0] in text} "
          f"same_as_first={text.strip() == results[0][0].strip()}")


if __name__ == "__main__":
    main()
