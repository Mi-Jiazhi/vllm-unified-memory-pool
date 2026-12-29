# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import time
from concurrent.futures import ThreadPoolExecutor

import httpx


def run_batch(url: str, *, label: str, max_tokens: int) -> None:
    base = "The quick brown fox jumps over the lazy dog. "
    prompts = [
        base * 520 + "\nQuestion: summarize this text.",
        base * 540 + "\nQuestion: what animal is mentioned first?",
        base * 560 + "\nQuestion: write the final word.",
        base * 580 + "\nQuestion: provide a continuation.",
    ]

    def send(index: int) -> tuple[int, int]:
        response = httpx.post(
            f"{url}/v1/chat/completions",
            json={
                "model": os.environ["MODEL"],
                "messages": [{"role": "user", "content": prompts[index]}],
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "stream": False,
            },
            headers={
                "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
                "X-Request-Id": f"unified-kv-nsys-{label}-{index}",
            },
            timeout=1800.0,
        )
        response.raise_for_status()
        payload = response.json()
        content = payload["choices"][0]["message"]["content"]
        return index, len(content)

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=len(prompts)) as executor:
        results = list(executor.map(send, range(len(prompts))))
    elapsed = time.perf_counter() - started
    print({"label": label, "elapsed_s": elapsed, "results": results})


def main() -> None:
    url = os.environ.get("UNIFIED_KV_PROFILE_PROXY_URL", "http://127.0.0.1:18192")
    run_batch(url, label="warmup", max_tokens=4)
    run_batch(url, label="profile", max_tokens=16)


if __name__ == "__main__":
    main()
