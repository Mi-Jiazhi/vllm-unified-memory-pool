"""Print where each LongBench regression mismatch diverges from the golden."""

import json
import re
import sys

for path in sys.argv[1:]:
    text = open(path).read()
    print(path)
    pattern = r"Mismatch for sample (\w+):\nExpected:\n(\{.*?\n\})\nActual:\n(\{.*?\n\})"
    for match in re.finditer(pattern, text, re.S):
        expected, actual = json.loads(match[2]), json.loads(match[3])
        exp_ids, act_ids = expected["output_token_ids"], actual["output_token_ids"]
        k = next(
            (i for i, (x, y) in enumerate(zip(exp_ids, act_ids)) if x != y),
            min(len(exp_ids), len(act_ids)),
        )
        print(f"  {match[1]} diverges at token {k}")
        print(f"    expected {exp_ids[max(0, k - 2):k + 3]} "
              f"{expected['finish_reason']} {expected['output_text'][:50]!r}")
        print(f"    actual   {act_ids[max(0, k - 2):k + 3]} "
              f"{actual['finish_reason']} {actual['output_text'][:50]!r}")
