#!/usr/bin/env python3
"""Concurrent long-context retrieval gate for the Ref36 vLLM path.

The script sizes four deterministic archive prompts with the server's own
tokenizer, places a unique retrieval code at a different relative position in
each prompt, submits them together, and reports retrieval plus timing. It uses
only the Python standard library.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import time
import urllib.request

POSITIONS = (0.02, 0.33, 0.66, 0.95)
KEYS = (
    "MERIDIAN-48271",
    "ORCHARD-71539",
    "LANTERN-26483",
    "COMPASS-93617",
)
RECORD = (
    "Archive record {index:05d}: cedar lamp, blue folder, brass compass, "
    "and linen map were inventoried in the west room.\n"
)


def post(url: str, body: dict, timeout: int = 1800) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def make_prompt(records: int, key: str, position: float) -> str:
    split = round(records * position)
    before = "".join(RECORD.format(index=i) for i in range(split))
    after = "".join(RECORD.format(index=i) for i in range(split, records))
    return (
        "Read the archive and remember the unique retrieval code when it "
        "appears. Ignore the routine inventory entries.\n"
        f"{before}CRITICAL RETRIEVAL CODE: {key}. Remember it exactly.\n"
        f"{after}Question: What is the exact retrieval code? Answer with the "
        "code.\n"
    )


def token_count(base_url: str, model: str, prompt: str) -> int:
    response = post(
        f"{base_url}/tokenize",
        {"model": model, "prompt": prompt, "add_special_tokens": True},
    )
    return response["count"]


def size_records(base_url: str, model: str, target_tokens: int) -> int:
    records = max(1, target_tokens // 24)
    for _ in range(5):
        prompt = make_prompt(records, KEYS[0], POSITIONS[0])
        count = token_count(base_url, model, prompt)
        if abs(count - target_tokens) <= 128:
            return records
        records = max(1, round(records * target_tokens / count))
    return records


def complete(
    base_url: str,
    model: str,
    prompt: str,
    key: str,
    max_tokens: int,
) -> dict:
    started = time.perf_counter()
    response = post(
        f"{base_url}/v1/completions",
        {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0,
        },
    )
    wall = time.perf_counter() - started
    text = response["choices"][0]["text"]
    usage = response["usage"]
    return {
        "key": key,
        "recovered": key in text,
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"],
        "wall_seconds": wall,
        "text": text,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:18320")
    parser.add_argument("--model", default="dsv4-flash")
    parser.add_argument("--target-tokens", type=int, default=59000)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument(
        "--indices",
        default="0,1,2,3",
        help="comma-separated prompt indices from 0 through 3",
    )
    parser.add_argument("--output")
    args = parser.parse_args()

    indices = tuple(int(value) for value in args.indices.split(",") if value)
    if not indices or any(index not in range(len(KEYS)) for index in indices):
        parser.error("--indices must select one or more values from 0,1,2,3")

    records = size_records(args.base_url, args.model, args.target_tokens)
    prompts = [make_prompt(records, KEYS[index], POSITIONS[index]) for index in indices]
    counts = [token_count(args.base_url, args.model, prompt) for prompt in prompts]

    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(indices)) as executor:
        futures = [
            executor.submit(
                complete,
                args.base_url,
                args.model,
                prompt,
                KEYS[index],
                args.max_tokens,
            )
            for prompt, index in zip(prompts, indices, strict=True)
        ]
        results = [future.result() for future in futures]
    wall = time.perf_counter() - started

    artifact = {
        "target_tokens": args.target_tokens,
        "records": records,
        "indices": indices,
        "needle_positions": [POSITIONS[index] for index in indices],
        "tokenizer_counts": counts,
        "wall_seconds": wall,
        "total_prompt_tokens": sum(item["prompt_tokens"] for item in results),
        "all_recovered": all(item["recovered"] for item in results),
        "results": results,
    }
    rendered = json.dumps(artifact, indent=2)
    print(rendered)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as output:
            output.write(rendered + "\n")
    return 0 if artifact["all_recovered"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
