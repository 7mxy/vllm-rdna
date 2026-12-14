"""Bounded native-chat sustained decode on controlled engineering-record contexts.

This synthetic workload is not a production workload distribution. Preserve EOS
and flag short answers rather than treating six-token retrieval as sustained decode.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import urllib.request


def event_summary(events, actual):
    if not events or sum(count for _, count in events) != actual:
        raise ValueError("Incomplete streamed token accounting")
    seconds = events[-1][0] - events[0][0]
    count = actual - events[0][1]
    return dict(decode_seconds=seconds, decode_tokens=count,
                decode_tok_s=count/seconds if seconds > 0 else None,
                first_chunk_tokens=events[0][1], short_sample=actual < 256,
                sustained_sample=actual >= 256 and seconds > 0)


def self_test():
    assert event_summary([[1., 4], [2., 3], [3., 3]], 10)["decode_tok_s"] == 3.
    assert event_summary([[1., 4]], 4)["short_sample"]
    assert event_summary([[1., 4], [3., 508]], 512)["sustained_sample"]
    try:
        event_summary([[1., 4], [3., 508]], 511)
    except ValueError:
        pass
    else:
        raise AssertionError("Missing accounting guard")


def fixture(records, target):
    rows = [f"Sustained engineering review fixture target={target}; revision=20261116.\n",
            "The following records describe a fictional distributed storage service.\n"]
    for i in range(records):
        rows.append(f"Review record {i:05d}: component shard-{i%37:02d}, epoch {i//37}, "
            f"writes {100+i%911}/s, read latency {3+i%31} ms, retry budget {1+i%5}, "
            f"queue depth {i%47}, cache policy {'write-through' if i%2 else 'write-back'}. "
            "Risks include stale replicas, partial failures, duplicate retries and overload. "
            "Required invariants: durable acknowledgement, bounded retries, tenant isolation, "
            "and observable recovery without silently discarding accepted writes.\n")
    rows.append("\nWrite a detailed engineering review of this service, with at least 900 words. "
        "Use sections for consistency, durability, backpressure, retry safety, isolation, "
        "monitoring and recovery. Give concrete failure scenarios and mitigations. "
        "Include Python pseudocode for idempotent retry handling and a numbered test plan. "
        "Do not list the archive records verbatim; explain trade-offs and operational checks.\n")
    return "".join(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("base", nargs="?")
    parser.add_argument("destination", nargs="?")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    self_test()
    if args.self_test:
        print("LONG_DECODE_CPU_TESTS passed")
        return
    if not args.base or not args.destination:
        parser.error("base and destination required")
    out = Path(args.destination)
    out.mkdir(exist_ok=False)

    def post(path, body, timeout=60):
        request = urllib.request.Request(args.base+path, json.dumps(body).encode(), {"Content-Type":"application/json"})
        return urllib.request.urlopen(request, timeout=timeout)

    def metrics():
        with urllib.request.urlopen(args.base+"/metrics", timeout=10) as response:
            return response.read().decode()

    for target in (59000, 131072, 200000):
        folder = out/str(target)
        folder.mkdir()
        row = dict(target_tokens=target, events=[], token_ids=[], logprobs=[], content="", reasoning="")
        try:
            records = max(1, target//100)
            for _ in range(8):
                text = fixture(records, target)
                with post("/tokenize", dict(model="dsv4-flash", prompt=text, add_special_tokens=True), 120) as response:
                    ids = json.load(response)["tokens"]
                if target-256 <= len(ids) <= target-64:
                    break
                records = max(1, int(records*(target-144)/len(ids)))
            else:
                raise RuntimeError("Could not construct declared context length")
            system = "You are a careful storage systems engineer. Write the requested detailed technical review."
            plan = dict(target_tokens=target, raw_prompt_tokens=len(ids), records=records,
                        prompt_sha256=hashlib.sha256(text.encode()).hexdigest(),
                        prompt_ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                        system=system, thinking=False, max_tokens=512, temperature=0, seed=0,
                        context_cap=204800, minimum_sustained_output=256, ignore_eos=False,
                        caveat="Controlled synthetic engineering-record context, not a representative production distribution; native-chat actual tokens are in usage.")
            with (folder/"plan.json").open("x") as stream:
                json.dump(plan, stream, indent=2)
            before = metrics()
            row["metrics_before"] = before
            for name in ("num_requests_running", "num_requests_waiting"):
                values = re.findall(r"^vllm:"+name+r"\{[^}]*\} ([0-9.e+]+)$", before, re.M)
                if not values or any(float(value) for value in values):
                    raise RuntimeError("Scheduler not idle")
            started = time.perf_counter()
            with post("/v1/chat/completions", dict(model="dsv4-flash", messages=[dict(role="system", content=system),
                dict(role="user", content=text)], chat_template_kwargs=dict(thinking=False), max_tokens=512,
                temperature=0, seed=0, return_token_ids=True, logprobs=True, top_logprobs=5,
                stream=True, stream_options=dict(include_usage=True)), 1200) as response:
                for raw in response:
                    if time.perf_counter()-started > 1200:
                        raise TimeoutError("Request exceeded bounded wall budget")
                    if not raw.startswith(b"data: ") or raw.strip().endswith(b"[DONE]"):
                        continue
                    value = json.loads(raw[6:])
                    if "error" in value:
                        raise RuntimeError(value["error"])
                    if value.get("usage"):
                        row["usage"] = value["usage"]
                    for choice in value.get("choices", []):
                        delta = choice.get("delta") or {}
                        chunk = choice.get("token_ids") or delta.get("token_ids") or []
                        if chunk:
                            row["events"].append([time.perf_counter()-started, len(chunk)])
                            row["token_ids"].extend(chunk)
                        row["content"] += delta.get("content") or ""
                        row["reasoning"] += delta.get("reasoning") or delta.get("reasoning_content") or ""
                        row["logprobs"].extend((choice.get("logprobs") or {}).get("content") or [])
                        if choice.get("finish_reason"):
                            row["finish_reason"] = choice["finish_reason"]
            row["wall_s"] = time.perf_counter()-started
            row["ttft_s"] = row["events"][0][0] if row["events"] else None
            row.update(event_summary(row["events"], row["usage"]["completion_tokens"]))
            if row["usage"]["prompt_tokens"]+512 > 204800:
                raise RuntimeError("Context budget violation")
            if abs(row["usage"]["prompt_tokens"]-target) > 512:
                raise RuntimeError("Actual context differs from declared target")
            row["metrics_after"] = metrics()
        except Exception as exc:
            row["error"] = repr(exc)
            raise
        finally:
            with (folder/"result.json").open("x") as stream:
                json.dump(row, stream, indent=2)
        print("LONG_DECODE "+json.dumps({key:row.get(key) for key in
            ("target_tokens", "usage", "ttft_s", "decode_tok_s", "decode_tokens", "short_sample", "finish_reason")}), flush=True)


if __name__ == "__main__":
    main()
