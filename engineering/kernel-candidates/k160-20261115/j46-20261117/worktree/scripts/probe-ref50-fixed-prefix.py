"""Measure next-token variability for identical teacher-forced token prefixes.

This is a diagnostic, not a substitute for any established correctness gate.
"""

import argparse
import concurrent.futures
import hashlib
import json
import urllib.request
from pathlib import Path


def post(base, endpoint, body):
    request = urllib.request.Request(
        base + endpoint, json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=900) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:18320")
    parser.add_argument("--model", default="dsv4-flash")
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--prefix-tokens", type=int, default=54)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--fresh-reference", action="store_true")
    args = parser.parse_args()
    if args.prefix_tokens < 0 or args.repeats < 1:
        parser.error("invalid prefix length or repeat count")
    if args.output.exists():
        parser.error("output already exists; refusing to run or overwrite evidence")
    records = [json.loads(line) for line in args.capture.read_text().splitlines()]
    record = next(item for item in records
                  if item.get("kind") == "response" and item["prompt"] == args.prompt)
    fresh = None
    if args.fresh_reference:
        fresh = post(args.base_url, "/v1/completions", {
            "model": args.model, "prompt": args.prompt,
            "max_tokens": args.prefix_tokens + 1, "temperature": 0,
            "ignore_eos": True, "logprobs": 10,
            "return_tokens_as_token_ids": True,
        })
        generated = fresh["choices"][0]["logprobs"]["tokens"]
    else:
        generated = record["result"]["tokens"]
    if not 0 <= args.prefix_tokens <= len(generated) or args.repeats < 1:
        parser.error("invalid prefix length or repeat count")
    continuation = []
    for token in generated[:args.prefix_tokens]:
        if not token.startswith("token_id:"):
            parser.error("capture must contain explicit token_id tokens")
        continuation.append(int(token.removeprefix("token_id:")))
    with args.output.open("x") as output:
        tokenized = post(args.base_url, "/tokenize", {
            "model": args.model, "prompt": args.prompt, "add_special_tokens": True,
        })
        prefix = tokenized["tokens"] + continuation
        if fresh is not None and fresh["usage"]["prompt_tokens"] != len(tokenized["tokens"]):
            raise RuntimeError("Tokenized prompt length differs from reference request")
        reference_next = generated[args.prefix_tokens] if args.prefix_tokens < len(generated) else None
        output.write(json.dumps({
            "kind": "provenance", "input_ids": prefix,
            "capture": str(args.capture),
            "capture_sha256": hashlib.sha256(args.capture.read_bytes()).hexdigest(),
            "prefix_tokens": args.prefix_tokens, "repeats": args.repeats,
            "reference_next_token": reference_next,
            "fresh_reference": fresh,
            "note": "One-token prefill path; not cached autoregressive decode parity",
        }) + "\n")
        output.flush()

        def complete(_):
            return post(args.base_url, "/v1/completions", {
                "model": args.model, "prompt": prefix, "max_tokens": 1,
                "temperature": 0, "ignore_eos": True, "logprobs": 10,
                "return_tokens_as_token_ids": True,
            })

        choices = set()
        for repeat in range(args.repeats):
            for width in (1, 2, 4):
                with concurrent.futures.ThreadPoolExecutor(max_workers=width) as pool:
                    responses = list(pool.map(complete, range(width)))
                tokens = [item["choices"][0]["logprobs"]["tokens"][0]
                          for item in responses]
                choices.update(tokens)
                output.write(json.dumps({
                    "kind": "wave", "repeat": repeat, "width": width,
                    "responses": responses,
                }) + "\n")
                output.flush()
                print(json.dumps({"repeat": repeat, "width": width, "tokens": tokens}), flush=True)
        summary = {
            "kind": "run-completed", "distinct_next_tokens": sorted(choices),
            "reference_next_token": reference_next,
            "fresh_reference": args.fresh_reference,
        }
        output.write(json.dumps(summary) + "\n")
        print(json.dumps(summary))


if __name__ == "__main__":
    main()
