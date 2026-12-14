"""Additional native-chat retrieval diagnostic; never replaces the raw gate."""

import argparse
import concurrent.futures
import hashlib
import importlib.util
import json
import time
import urllib.error
import urllib.request
from pathlib import Path


def post(base, path, body):
    request = urllib.request.Request(
        base + path, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=1800) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {path}: {body}") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18320")
    parser.add_argument("--model", default="dsv4-flash")
    parser.add_argument("--target-tokens", type=int, default=59000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not 512 <= args.target_tokens <= 64000:
        parser.error("need absent output and target-tokens in [512,64000]")
    source = Path(__file__).with_name("bench-vllm-ref36-long-concurrency.py")
    spec = importlib.util.spec_from_file_location("ref50_chat_archive", source)
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    system = "Return only the requested exact secret key. Do not explain or format your answer."
    records = gate.size_records(args.base_url, args.model, args.target_tokens)
    requests = None
    counts = None
    for _ in range(6):
        requests = [[{"role": "system", "content": system}, {
            "role": "user", "content": gate.make_prompt(records, gate.KEYS[i], gate.POSITIONS[i]),
        }] for i in (0, 1)]
        counts = [post(args.base_url, "/tokenize", {
            "model": args.model, "messages": messages,
            "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "none"},
            "add_special_tokens": False,
        })["count"] for messages in requests]
        if all(abs(count - args.target_tokens) <= 128 for count in counts):
            break
        records = max(2, round(records * args.target_tokens / max(counts)))
    else:
        raise RuntimeError(f"Could not size rendered messages to target: {counts}")

    with args.output.open("x") as output:
        artifact = {
            "diagnostic": "native non-thinking chat; not raw exact-key gate",
            "target_tokens": args.target_tokens, "rendered_token_counts": counts,
            "archive_records": records,
            "archive_helper_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "message_sha256": [hashlib.sha256(json.dumps(m).encode()).hexdigest() for m in requests],
            "reasoning_effort": "none", "temperature": 0, "max_tokens": 64,
            "system": system, "requests": [], "complete": False,
        }
        output.write(json.dumps(artifact, indent=2) + "\n")
        output.flush()

        def generate(index):
            started = time.monotonic()
            result = {"index": index, "key": gate.KEYS[index], "key_present": False,
                      "exact_key_only": False, "token_count_matches_usage": False,
                      "response": None}
            try:
                response = post(args.base_url, "/v1/chat/completions", {
                    "model": args.model, "messages": requests[index],
                    "reasoning_effort": "none", "temperature": 0, "max_tokens": 64,
                    "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "none"},
                    "add_special_tokens": False,
                })
                result["response"] = response
                message = response["choices"][0]["message"]
                content = message.get("content") or ""
                if not isinstance(content, str):
                    raise TypeError("Expected string chat content")
                reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
                result.update({
                    "key_present": gate.KEYS[index] in content,
                    "exact_key_only": content.strip() == gate.KEYS[index],
                    "key_in_reasoning": isinstance(reasoning, str) and gate.KEYS[index] in reasoning,
                    "token_count_matches_usage": response.get("usage", {}).get("prompt_tokens") == counts[index],
                })
            except (OSError, RuntimeError, ValueError, KeyError, IndexError, TypeError) as exc:
                result["error"] = repr(exc)
            result["seconds"] = time.monotonic() - started
            return result

        started = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            for result in pool.map(generate, (0, 1)):
                artifact["requests"].append(result)
        artifact["wave_seconds"] = time.monotonic() - started
        artifact["complete"] = True
        artifact["keys_present"] = sum(item["key_present"] for item in artifact["requests"])
        artifact["exact_keys_only"] = sum(item["exact_key_only"] for item in artifact["requests"])
        output.seek(0)
        output.write(json.dumps(artifact, indent=2) + "\n")
        output.truncate()
        print(json.dumps(artifact, indent=2))
    return 0 if artifact["exact_keys_only"] == 2 and all(
        item["token_count_matches_usage"] for item in artifact["requests"]
    ) else 1


if __name__ == "__main__":
    raise SystemExit(main())
