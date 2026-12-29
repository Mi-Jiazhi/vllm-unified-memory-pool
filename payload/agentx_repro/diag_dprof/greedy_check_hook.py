#!/usr/bin/env python3
"""Diagnostics only: greedy outputs of fixed prompts, for A/B output checks.

GREEDY_N prompts (default 8), each the first GREEDY_CHARS characters (default
24000) of consecutive source files of the serving tree, go through the proxy
one at a time (batch 1 on both engines, so runs are comparable token for
token) with temperature 0 and GREEDY_MAX_TOKENS (default 96) tokens. A failed
request is retried up to 3 times.
Writes greedy_outputs.json (prompt sources and completion texts) into CASE_DIR.
Compare two runs with: python3 greedy_check_hook.py --compare A.json B.json
"""

import json
import os
import sys
import time
import urllib.request


def _compare(path_a: str, path_b: str) -> None:
    a = json.load(open(path_a))['outputs']
    b = json.load(open(path_b))['outputs']
    same = 0
    for index, (x, y) in enumerate(zip(a, b)):
        if x == y:
            same += 1
            continue
        prefix = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))
        print(f'prompt {index}: differs at char {prefix} of {len(x)}/{len(y)}')
    print(f'{same}/{len(a)} identical')


def main() -> None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    proxy = os.environ['PROXY_URL']
    case = os.environ.get('CASE_DIR', '.')
    n = int(os.environ.get('GREEDY_N', '8'))
    chars = int(os.environ.get('GREEDY_CHARS', '24000'))
    max_tokens = int(os.environ.get('GREEDY_MAX_TOKENS', '96'))
    root = os.path.join(os.environ['AGX_ROOT'], 'trees', os.environ.get('UKV_TREE_NAME', 'headrb1'),
                        'vllm', 'v1')
    sources = sorted(os.path.join(top, name) for top, _, names in os.walk(root)
                     for name in names if name.endswith('.py') and '__pycache__' not in top)
    sources = [path for path in sources if os.path.getsize(path) >= chars][:n]
    prompts = [f'Explain what the following code does.\n\n{open(path).read()[:chars]}\n\nExplanation:'
               for path in sources]
    outputs = [None] * len(prompts)

    def run(index: int) -> None:
        body = json.dumps({'model': 'dsv4-flash', 'prompt': prompts[index], 'max_tokens': max_tokens,
                           'temperature': 0}).encode()
        for attempt in range(4):
            request = urllib.request.Request(f'{proxy}/v1/completions', data=body,
                                             headers={'Content-Type': 'application/json'})
            try:
                with opener.open(request, timeout=3600) as response:
                    outputs[index] = json.loads(response.read())['choices'][0]['text']
                return
            except Exception as e:  # noqa: BLE001
                print(f'prompt {index} attempt {attempt}: {e!r}', flush=True)
                time.sleep(2)

    for index in range(len(prompts)):
        run(index)
    with open(os.path.join(case, 'greedy_outputs.json'), 'w') as sink:
        json.dump({'sources': [os.path.basename(p) for p in sources], 'outputs': outputs}, sink, indent=1)
    missing = sum(output is None for output in outputs)
    print(f'{len(prompts) - missing}/{len(prompts)} completions written')
    sys.exit(1 if missing else 0)


if __name__ == '__main__':
    if len(sys.argv) == 4 and sys.argv[1] == '--compare':
        _compare(sys.argv[2], sys.argv[3])
    else:
        main()
