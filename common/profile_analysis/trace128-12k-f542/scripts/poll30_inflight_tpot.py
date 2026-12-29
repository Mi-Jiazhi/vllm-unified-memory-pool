"""Sample decode-side running requests and generated-token counter."""

import argparse
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen


def read_metrics(url: str) -> tuple[int, int]:
    with urlopen(url, timeout=1) as response:
        body = response.read().decode()
    running = -1
    tokens = -1
    for line in body.splitlines():
        if not line or line.startswith("#"):
            continue
        name = line.split("{", 1)[0].split(" ", 1)[0]
        if name == "vllm:num_requests_running":
            running = int(float(line.rsplit(" ", 1)[1]))
        elif name in ("vllm:generation_tokens_total", "vllm:generation_tokens"):
            tokens = int(float(line.rsplit(" ", 1)[1]))
    return running, tokens


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--done-file", type=Path, required=True)
    parser.add_argument("--interval-ms", type=int, default=100)
    parser.add_argument("--max-seconds", type=int, default=900)
    args = parser.parse_args()
    deadline = time.monotonic() + args.max_seconds
    with args.output.open("w") as output:
        output.write("monotonic_ns\trunning\tgeneration_tokens\n")
        while time.monotonic() < deadline and not args.done_file.exists():
            try:
                running, tokens = read_metrics(args.url)
            except (OSError, URLError, ValueError):
                running = tokens = -1
            output.write(f"{time.monotonic_ns()}\t{running}\t{tokens}\n")
            output.flush()
            time.sleep(args.interval_ms / 1000)


if __name__ == "__main__":
    main()
