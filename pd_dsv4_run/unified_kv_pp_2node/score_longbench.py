"""Score accuracy_driver.py outputs against the LongBench-v2 answers.

usage: score_longbench.py <run_dir> [<run_dir> ...]

Reads <run_dir>/outputs.jsonl (sample_id, attempt, text per row), takes the
choice with compare_accuracy.py's pattern and compares it with the answer of
the same _id in LongBench-v2's data.json. Per run and attempt: correct /
parsed / total. Across the runs: per attempt, how many samples picked the same
choice (unparsed counts as its own choice).

--lenient also accepts Markdown emphasis around the choice
("The correct answer is **(C)**"), which the strict pattern misses.
"""

import collections
import itertools
import json
import os
import re
import sys
from pathlib import Path

ANSWER = re.compile(r'correct answer is \(?([A-D])\)?')
LENIENT = re.compile(r'correct answer is \**\(?([A-D])\)?')
DATA = Path(os.environ.get('HF_HOME', '/dockerdata/.cache/huggingface')) / 'datasets/THUDM/LongBench-v2/data.json'


def load(run: Path, pattern: re.Pattern) -> dict[tuple[str, int], str]:
    """(sample_id, attempt) -> parsed choice or '-'."""
    picks = {}
    for line in (run / 'outputs.jsonl').open():
        row = json.loads(line)
        if 'attempt' not in row or 'sample_id' not in row:
            continue
        match = pattern.search(row.get('text') or '')
        picks[row['sample_id'], row['attempt']] = match.group(1) if match else '-'
    return picks


def main() -> None:
    args = sys.argv[1:]
    pattern = ANSWER
    if '--lenient' in args:
        args.remove('--lenient')
        pattern = LENIENT
    gold = {item['_id']: item['answer'] for item in json.loads(DATA.read_text())}
    runs = {Path(arg).name: load(Path(arg), pattern) for arg in args}
    for name, picks in runs.items():
        by_attempt = collections.defaultdict(list)
        for (sample, attempt), choice in picks.items():
            by_attempt[attempt].append((choice, gold[sample]))
        for attempt, pairs in sorted(by_attempt.items()):
            correct = sum(choice == answer for choice, answer in pairs)
            parsed = sum(choice != '-' for choice, _ in pairs)
            print(f'{name} attempt {attempt}: correct {correct}/{len(pairs)} '
                  f'({correct / len(pairs):.1%}), parsed {parsed}/{len(pairs)}')
        both = [s for s, a in picks if a == 1 and (s, 2) in picks]
        agree = sum(picks[s, 1] == picks[s, 2] for s in both)
        print(f'{name} attempt 1 vs 2: same choice {agree}/{len(both)}')
    for (name_a, a), (name_b, b) in itertools.combinations(runs.items(), 2):
        for attempt in (1, 2):
            keys = [k for k in a if k[1] == attempt and k in b]
            same = sum(a[k] == b[k] for k in keys)
            print(f'{name_a} vs {name_b} attempt {attempt}: same choice {same}/{len(keys)}')


if __name__ == '__main__':
    main()
