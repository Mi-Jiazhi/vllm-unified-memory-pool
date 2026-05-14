"""Score existing LongBench prediction JSONL files without rewriting results."""

from __future__ import annotations

import argparse
import json
import os
import sys


def main() -> None:
    """Load prediction files from one directory and print LongBench scores."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--dataset", default="2wikimqa")
    args = parser.parse_args()

    sys.path.insert(0, os.path.join(os.getcwd(), ".sisyphus/test/longbench"))
    from eval import scorer  # pylint: disable=import-outside-toplevel

    for filename in sorted(os.listdir(args.pred_dir)):
        if not filename.endswith(".jsonl"):
            continue
        predictions: list[str] = []
        answers: list[list[str]] = []
        all_classes: list[list[str] | None] = []
        path = os.path.join(args.pred_dir, filename)
        with open(path, encoding="utf-8") as pred_file:
            for line in pred_file:
                row = json.loads(line)
                predictions.append(row["pred"])
                answers.append(row["answers"])
                all_classes.append(row.get("all_classes"))
        score = scorer(args.dataset, predictions, answers, all_classes)
        print(f"{filename}\t{len(predictions)}\t{score}")


if __name__ == "__main__":
    main()
