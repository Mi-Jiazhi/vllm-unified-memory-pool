#!/usr/bin/env python3
"""Diagnostics only: greedy decode with per-token logprobs, for A/B checks.

Runs are not bit-exact (q_det_1103: two identical-flag runs diverge within a
few dozen characters), so comparing texts cannot tell a bug from noise. This
hook records each generated token's logprob and top-LP_TOP alternatives;
--compare reads two runs and, per prompt, reports over the common token
prefix the largest logprob difference of the chosen tokens, and at the first
divergence each run's top-1 / top-2 margin. Noise diverges only where the
margin is near zero and keeps prefix logprobs close; reading wrong pages
moves logprobs and diverges at confident positions.

Prompts: GREEDY_N (8) prompts, the first GREEDY_CHARS (24000) characters of
consecutive source files of trees/GREEDY_SOURCE_TREE (headrb1_leakfix, fixed
so every tree gets the same prompts), sent one at a time (batch 1) with
temperature 0, GREEDY_MAX_TOKENS (96) tokens and logprobs=LP_TOP (5).
Writes greedy_logprobs.json into CASE_DIR.

Compare: python3 greedy_logprob_hook.py --compare A.json B.json
"""

import json
import os
import sys
import time
import urllib.request


def _compare(path_a: str, path_b: str) -> None:
    a = json.load(open(path_a))['outputs']
    b = json.load(open(path_b))['outputs']
    worst = 0.0
    confident = 0
    for index, (x, y) in enumerate(zip(a, b)):
        if x is None or y is None:
            print(f'prompt {index}: missing output')
            continue
        n = min(len(x['tokens']), len(y['tokens']))
        prefix = next((i for i in range(n) if x['tokens'][i] != y['tokens'][i]), n)
        diffs = [abs(x['logprobs'][i] - y['logprobs'][i]) for i in range(prefix)]
        max_diff = max(diffs, default=0.0)
        worst = max(worst, max_diff)
        line = (f'prompt {index}: common prefix {prefix}/{n} tokens, '
                f'max |dlogprob| {max_diff:.4f}, mean {sum(diffs) / max(len(diffs), 1):.4f}')
        if prefix < n:
            margins = []
            for run in (x, y):
                top = sorted(run['top'][prefix].values(), reverse=True)
                margins.append(top[0] - top[1] if len(top) > 1 else float('inf'))
            line += f', margin at divergence {margins[0]:.3f} / {margins[1]:.3f}'
            if min(margins) > 0.5:
                confident += 1
        print(line)
    print(f'worst prefix |dlogprob| {worst:.4f}; divergences with both margins > 0.5: {confident}')


def main() -> None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    proxy = os.environ['PROXY_URL']
    case = os.environ.get('CASE_DIR', '.')
    n = int(os.environ.get('GREEDY_N', '8'))
    chars = int(os.environ.get('GREEDY_CHARS', '24000'))
    max_tokens = int(os.environ.get('GREEDY_MAX_TOKENS', '96'))
    top = int(os.environ.get('LP_TOP', '5'))
    root = os.path.join(os.environ['AGX_ROOT'], 'trees',
                        os.environ.get('GREEDY_SOURCE_TREE', 'headrb1_leakfix'), 'vllm', 'v1')
    sources = sorted(os.path.join(dirpath, name) for dirpath, _, names in os.walk(root)
                     for name in names if name.endswith('.py') and '__pycache__' not in dirpath)
    sources = [path for path in sources if os.path.getsize(path) >= chars][:n]
    prompts = [f'Explain what the following code does.\n\n{open(path).read()[:chars]}\n\nExplanation:'
               for path in sources]
    outputs = [None] * len(prompts)

    def run(index: int) -> None:
        body = json.dumps({'model': 'dsv4-flash', 'prompt': prompts[index], 'max_tokens': max_tokens,
                           'temperature': 0, 'logprobs': top}).encode()
        for attempt in range(4):
            request = urllib.request.Request(f'{proxy}/v1/completions', data=body,
                                             headers={'Content-Type': 'application/json'})
            try:
                with opener.open(request, timeout=3600) as response:
                    choice = json.loads(response.read())['choices'][0]
                lp = choice['logprobs']
                outputs[index] = {'text': choice['text'], 'tokens': lp['tokens'],
                                  'logprobs': lp['token_logprobs'], 'top': lp['top_logprobs']}
                return
            except Exception as e:  # noqa: BLE001
                print(f'prompt {index} attempt {attempt}: {e!r}', flush=True)
                time.sleep(2)

    for index in range(len(prompts)):
        run(index)
    with open(os.path.join(case, 'greedy_logprobs.json'), 'w') as sink:
        json.dump({'sources': [os.path.basename(p) for p in sources], 'outputs': outputs}, sink, indent=1)
    missing = sum(output is None for output in outputs)
    print(f'{len(prompts) - missing}/{len(prompts)} completions written')
    sys.exit(1 if missing else 0)


if __name__ == '__main__':
    if len(sys.argv) == 4 and sys.argv[1] == '--compare':
        _compare(sys.argv[2], sys.argv[3])
    else:
        main()
