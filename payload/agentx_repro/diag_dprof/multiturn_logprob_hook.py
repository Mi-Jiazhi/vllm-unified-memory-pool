#!/usr/bin/env python3
"""Diagnostics only: does a second turn read correct KV through a prefix hit?

Each of MT_N (8) conversations is a long code prompt (MT_CHARS, 90000
characters of consecutive source files of trees/GREEDY_SOURCE_TREE) plus a
question; even conversations run in thinking mode, odd ones in chat mode.
Prompts are rendered with the model's encoding/encoding_dsv4.py and sent to
/v1/completions, because the AgentX proxy forces thinking mode on chat
requests (--inject-thinking-high); a chat-mode prompt ends with
<｜Assistant｜></think>, which is what decides a generated-token store export.
Turn 1 runs all conversations concurrently, so the
consumer's writebacks displace pages in the producer pool. After MT_WAIT_S
(30 s, for restores to finish) turn 2 = turn 1 + a fixed assistant reply (not
the model's output, as in trace replay) + a follow-up, sent one at a time with
temperature 0, MT_MAX_TOKENS (64) tokens and top_logprobs=LP_TOP (5): its
prompt prefix hits the producer prefix cache or the store. Then each turn 2 is
repeated with a cache_salt (no prefix hit, full prefill) as the cold control.

Reading wrong pages through the hit moves logprobs and diverges at confident
positions; noise diverges only where the top-1 / top-2 margin is near zero.
Writes multiturn_logprobs.json into CASE_DIR.

Compare: multiturn_logprob_hook.py --compare RUN.json [OTHER.json]
  one file: turn 2 hit vs cold per conversation; two files: hit vs hit.
"""

import json
import os
import sys
import threading
import time
import urllib.request

REPLY = ("I have read the code above. It defines several classes and helper "
         "functions; I will answer questions about it next.")
QUESTION = "Summarize the purpose of the first class in the code above in two sentences."
FOLLOW_UP = "Which function in the code above is the longest, and what does it return?"


def _diff(x, y):
    n = min(len(x["tokens"]), len(y["tokens"]))
    prefix = next((i for i in range(n) if x["tokens"][i] != y["tokens"][i]), n)
    diffs = [abs(x["logprobs"][i] - y["logprobs"][i]) for i in range(prefix)]
    line = (f"common prefix {prefix}/{n}, max |dlogprob| {max(diffs, default=0.0):.4f}, "
            f"mean {sum(diffs) / max(len(diffs), 1):.4f}")
    confident = False
    if prefix < n:
        margins = []
        for run in (x, y):
            top = sorted(run["top"][prefix].values(), reverse=True)
            margins.append(top[0] - top[1] if len(top) > 1 else float("inf"))
        line += f", margin at divergence {margins[0]:.3f} / {margins[1]:.3f}"
        confident = min(margins) > 0.5
    return line, max(diffs, default=0.0), confident


def _compare(paths):
    runs = [json.load(open(p))["conversations"] for p in paths]
    worst, confident = 0.0, 0
    for index, conv in enumerate(runs[0]):
        pairs = ([(conv["hit"], conv["cold"])] if len(runs) == 1
                 else [(conv["hit"], runs[1][index]["hit"])])
        for x, y in pairs:
            if x is None or y is None:
                print(f"conversation {index} ({conv['mode']}): missing output")
                continue
            line, w, c = _diff(x, y)
            worst = max(worst, w)
            confident += c
            print(f"conversation {index} ({conv['mode']}, cached {x.get('cached')}): {line}")
    print(f"worst prefix |dlogprob| {worst:.4f}; divergences with both margins > 0.5: {confident}")


def main():
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    proxy = os.environ["PROXY_URL"]
    case = os.environ.get("CASE_DIR", ".")
    n = int(os.environ.get("MT_N", "8"))
    chars = int(os.environ.get("MT_CHARS", "90000"))
    max_tokens = int(os.environ.get("MT_MAX_TOKENS", "64"))
    wait_s = float(os.environ.get("MT_WAIT_S", "30"))
    top = int(os.environ.get("LP_TOP", "5"))
    root = os.path.join(os.environ["AGX_ROOT"], "trees",
                        os.environ.get("GREEDY_SOURCE_TREE", "headrb1_leakfix"), "vllm")
    sources = sorted(os.path.join(d, f) for d, _, names in os.walk(root)
                     for f in names if f.endswith(".py") and "__pycache__" not in d)
    docs, text = [], ""
    for path in sources:
        text += open(path).read()
        if len(text) >= chars:
            docs.append(text[:chars])
            text = ""
        if len(docs) == n:
            break

    sys.path.insert(0, os.path.join(os.environ["MODEL_PATH"], "encoding"))
    from encoding_dsv4 import encode_messages

    def chat(messages, mode, tokens, salt=None, logprobs=True):
        prompt = encode_messages(messages, thinking_mode=mode, add_default_bos_token=False)
        body = {"model": "dsv4-flash", "prompt": prompt, "max_tokens": tokens,
                "temperature": 0}
        if logprobs:
            body["logprobs"] = top
        if salt:
            body["cache_salt"] = salt
        for attempt in range(4):
            request = urllib.request.Request(f"{proxy}/v1/completions",
                                             data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"})
            try:
                with opener.open(request, timeout=3600) as response:
                    reply = json.loads(response.read())
                choice = reply["choices"][0]
                out = {"text": choice["text"], "prompt_tail": prompt[-40:],
                       "usage": reply.get("usage"),
                       "cached": ((reply.get("usage") or {}).get("prompt_tokens_details")
                                  or {}).get("cached_tokens")}
                if logprobs:
                    lp = choice["logprobs"]
                    out.update(tokens=lp["tokens"], logprobs=lp["token_logprobs"],
                               top=lp["top_logprobs"])
                return out
            except Exception as e:  # noqa: BLE001
                print(f"{mode} attempt {attempt}: {e!r}", flush=True)
                time.sleep(2)
        return None

    convs = [{"mode": "thinking" if i % 2 == 0 else "chat",
              "turn1": [{"role": "user", "content": f"{doc}\n\n{QUESTION}"}]}
             for i, doc in enumerate(docs)]
    threads = [threading.Thread(target=lambda c=c: c.update(
        first=chat(c["turn1"], c["mode"], 128, logprobs=False))) for c in convs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    time.sleep(wait_s)
    for i, c in enumerate(convs):
        c["turn2"] = c["turn1"] + [{"role": "assistant", "content": REPLY},
                                   {"role": "user", "content": FOLLOW_UP}]
        c["hit"] = chat(c["turn2"], c["mode"], max_tokens)
    for i, c in enumerate(convs):
        c["cold"] = chat(c["turn2"], c["mode"], max_tokens, salt=f"cold-{i}-{time.time()}")
    result = [{k: c.get(k) for k in ("mode", "first", "hit", "cold")} for c in convs]
    with open(os.path.join(case, "multiturn_logprobs.json"), "w") as sink:
        json.dump({"conversations": result}, sink, indent=1)
    missing = sum(c[k] is None for c in result for k in ("first", "hit", "cold"))
    print(f"{len(result)} conversations, {missing} missing outputs")
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    if len(sys.argv) in (3, 4) and sys.argv[1] == "--compare":
        _compare(sys.argv[2:])
    else:
        main()
