"""Matched chat benchmarks with token-ID timed steady overlap and acceptance deltas."""
import concurrent.futures
import json
from pathlib import Path
import re
import statistics
import sys
import threading
import time
import urllib.request

BASE, destination = sys.argv[1:3]
OUT = Path(destination)
if OUT.exists():
    raise FileExistsError(OUT)
PROMPTS = [
    "Write a Python function that parses an nginx access log line into a dict, with error handling, and explain each step.",
    "Explain how a B-tree differs from an LSM tree for write-heavy workloads, with concrete trade-offs.",
    "Review this idea critically: caching JWT validation results in Redis keyed by token hash. List risks and mitigations.",
    "Describe how to bisect a performance regression across 200 commits in a C++ project, with concrete commands.",
]


def metrics():
    with urllib.request.urlopen(BASE + "/metrics", timeout=10) as response:
        return response.read().decode()


def request(prompt, barrier=None, limit=400):
    body = dict(model="dsv4-flash", messages=[dict(role="user", content=prompt)],
                max_tokens=limit, temperature=0, seed=0, stream=True,
                return_token_ids=True, stream_options=dict(include_usage=True))
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    if barrier:
        barrier.wait(timeout=30)
    started = time.perf_counter()
    events, token_ids, content, reasoning = [], [], [], []
    usage, finish = None, None
    with urllib.request.urlopen(req, timeout=180) as response:
        for raw in response:
            if not raw.startswith(b"data: ") or raw.strip().endswith(b"[DONE]"):
                continue
            obj = json.loads(raw[6:])
            if "error" in obj:
                raise RuntimeError(obj["error"])
            usage = obj.get("usage") or usage
            now = time.perf_counter()
            for choice in obj.get("choices", []):
                delta = choice.get("delta") or {}
                ids = choice.get("token_ids") or delta.get("token_ids") or []
                if ids:
                    events.append([now, len(ids)])
                    token_ids.extend(ids)
                content.append(delta.get("content") or "")
                reasoning.append(delta.get("reasoning") or delta.get("reasoning_content") or "")
                finish = choice.get("finish_reason") or finish
    ended = time.perf_counter()
    if not usage or not events or len(token_ids) != usage["completion_tokens"]:
        raise RuntimeError("Missing or incomplete token-ID event accounting")
    # Exclude the entire first speculative output chunk, not just one token.
    decode_tokens = len(token_ids) - events[0][1]
    decode_seconds = events[-1][0] - events[0][0]
    return dict(prompt=prompt, token_ids=token_ids, content="".join(content),
                reasoning="".join(reasoning), events=events, started=started, ended=ended,
                ttft_s=events[0][0]-started, wall_s=ended-started,
                decode_tok_s=decode_tokens/decode_seconds,
                first_chunk_tokens=events[0][1], finish=finish, usage=usage)


def acceptance_delta(before, after):
    def select(text):
        found = {}
        for line in text.splitlines():
            if line.startswith("vllm:spec_decode_") and "_created" not in line:
                key, value = line.rsplit(" ", 1)
                found[key] = float(value)
        return found
    a, b = select(before), select(after)
    return {key: value-a.get(key, 0) for key, value in b.items()}


def completed_requests(text):
    return sum(float(value) for value in re.findall(
        r"^vllm:request_success_total\{[^}]*\} ([0-9.e+]+)$", text, re.M))


report = dict(base=BASE, protocol=dict(
    temperature=0, seed=0, max_tokens=400, prefix_cache="server configuration unchanged",
    warmup="each of the four prompts once with 8 output tokens",
    steady_interval="latest first chunk to earliest last chunk; arrival-time token accounting",
    decode_metric="exclude all tokens in first speculative chunk; end at last token event",
), runs=[])
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    list(pool.map(lambda prompt: request(prompt, limit=8), PROMPTS))
for concurrency in (1, 3, 4):
    before = metrics()
    for name in ("num_requests_running", "num_requests_waiting"):
        values = re.findall(r"^vllm:"+name+r"\{[^}]*\} ([0-9.e+]+)$", before, re.M)
        if not values or any(float(value) for value in values):
            raise RuntimeError("Unrelated production request detected before benchmark")
    started = time.perf_counter()
    if concurrency == 1:
        rows = [request(prompt) for prompt in PROMPTS]
        steady = None
    else:
        barrier = threading.Barrier(concurrency)
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            rows = list(pool.map(lambda prompt: request(prompt, barrier), PROMPTS[:concurrency]))
        lo = max(row["events"][0][0] for row in rows)
        hi = min(row["events"][-1][0] for row in rows)
        if hi <= lo:
            raise RuntimeError("No steady concurrent decode overlap")
        count = sum(n for row in rows for timestamp, n in row["events"] if lo < timestamp <= hi)
        steady = dict(seconds=hi-lo, output_tokens=count, aggregate_tok_s=count/(hi-lo))
    wall = time.perf_counter()-started
    after = metrics()
    run = dict(concurrency=concurrency, wall_s=wall,
               aggregate_wall_tok_s=sum(row["usage"]["completion_tokens"] for row in rows)/wall,
               mean_request_decode_tok_s=statistics.mean(row["decode_tok_s"] for row in rows),
               ttft_s=[row["ttft_s"] for row in rows],
               per_request_decode_tok_s=[row["decode_tok_s"] for row in rows],
               steady_overlap=steady, acceptance_delta=acceptance_delta(before, after),
               requests=rows, metrics_before=before, metrics_after=after)
    run["completed_request_delta"] = completed_requests(after)-completed_requests(before)
    run["uncontaminated_request_accounting"] = run["completed_request_delta"] == len(rows)
    report["runs"].append(run)
    with OUT.open("w") as stream:
        json.dump(report, stream, indent=2)
    print("MATCHED_DECODE " + json.dumps({key: run[key] for key in (
        "concurrency", "aggregate_wall_tok_s", "mean_request_decode_tok_s",
        "ttft_s", "per_request_decode_tok_s", "steady_overlap"
    )}), flush=True)
    if not run["uncontaminated_request_accounting"]:
        raise RuntimeError("Completed-request count mismatch; retain but do not qualify benchmark")
