#!/usr/bin/env python3
"""Measure short-prompt decode throughput at graph widths 1, 2, and 4."""

import argparse
import concurrent.futures
import json
import time
import urllib.request

PROMPTS = (
    "The capital of France is",
    "In mathematics, a prime number is",
    "A short recipe for vegetable soup begins",
    "The printing press changed Europe because",
)


def complete(url: str, model: str, prompt: str, max_tokens: int) -> dict:
    body = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "ignore_eos": True,
    }
    request = urllib.request.Request(
        url,
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=900) as response:
        return json.load(response)


def run_width(url: str, model: str, width: int, max_tokens: int) -> dict:
    start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=width) as executor:
        futures = [
            executor.submit(complete, url, model, PROMPTS[i], max_tokens)
            for i in range(width)
        ]
        responses = [future.result() for future in futures]
    wall = time.perf_counter() - start
    generated = sum(item["usage"]["completion_tokens"] for item in responses)
    return {
        "concurrency": width,
        "generated_tokens": generated,
        "wall_seconds": wall,
        "aggregate_tokens_per_second": generated / wall,
        "texts": [item["choices"][0]["text"] for item in responses],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:18320/v1/completions")
    parser.add_argument("--model", default="dsv4-flash")
    parser.add_argument("--max-tokens", type=int, default=32)
    args = parser.parse_args()

    results = [
        run_width(args.url, args.model, width, args.max_tokens) for width in (1, 2, 4)
    ]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
