"""Warm distinct131K/131K/8K/8K contexts, then hold all four live for a finite decode."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import re
import sys
import threading
import time
import traceback
import urllib.request

ROOT = Path(__file__).resolve().parent
BASE, TAG = sys.argv[1:3]
OUT = ROOT / TAG
OUT.mkdir(exist_ok=False)
SYSTEM = "Return the exact retrieval code first, then give a long numbered archival verification checklist."
cases = [(131072, "GLADE-31001"), (131072, "MARSH-31002"),
         (8192, "FJORD-31003"), (8192, "DELTA-31004")]


def post(path, body, timeout=30):
    return urllib.request.urlopen(urllib.request.Request(BASE+path, json.dumps(body).encode(),
        {"Content-Type": "application/json"}), timeout=timeout)


def metrics():
    with urllib.request.urlopen(BASE+"/metrics", timeout=10) as response:
        return response.read().decode()


def values(text, name):
    return [float(value) for value in re.findall(r"^vllm:"+name+r"\{[^}]*\} ([0-9.e+]+)$", text, re.M)]


def delta(before, after, name):
    return sum(values(after, name))-sum(values(before, name))


def idle():
    text = metrics()
    for name in ("num_requests_running", "num_requests_waiting"):
        found = values(text, name)
        if not found or any(found):
            raise RuntimeError("Scheduler busy; do not mix capacity probe with unrelated work")
    return text


prompts, plans = [], []
for index, (target, key) in enumerate(cases):
    records = max(1, (target-100)//26)
    for _ in range(5):
        rows = [f"Archive identity {index}. Remember its unique retrieval code.\n"]
        for position in range(records):
            if position == round(records*0.33):
                rows.append(f"CRITICAL RETRIEVAL CODE: {key}. Remember it exactly.\n")
            rows.append(f"Archive record {position:05d}: cedar lamp, blue folder, brass compass, "
                        "and linen map were inventoried in the west room.\n")
        rows.append("Question: What is the exact retrieval code? Answer with the code first.\n")
        prompt = "".join(rows)
        with post("/tokenize", dict(model="dsv4-flash", prompt=prompt), 120) as response:
            count = len(json.load(response)["tokens"])
        if target-160 <= count <= target-64:
            break
        records = max(1, int(records*(target-100)/count))
    else:
        raise RuntimeError("Capacity fixture length construction failed")
    prompts.append(prompt)
    plans.append(dict(index=index, key=key, raw_tokens=count, target=target,
                      prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest()))
(OUT / "plan.json").write_text(json.dumps(dict(base=BASE, cases=plans, system=SYSTEM,
    strategy="Prewarm each identical native-chat prompt with1output token, then concurrent128-token ignore-EOS load. "
             "This is a synthetic capacity/correctness stress gate, not a real-prompt throughput metric."), indent=2))


def complete(index, count, barrier=None):
    request = dict(model="dsv4-flash", messages=[dict(role="system", content=SYSTEM),
        dict(role="user", content=prompts[index])], chat_template_kwargs=dict(thinking=False),
        max_tokens=count, ignore_eos=True, temperature=0, seed=0, stream=True,
        return_token_ids=True, stream_options=dict(include_usage=True))
    if barrier:
        barrier.wait(timeout=30)
    row = dict(index=index, key=cases[index][1], token_ids=[], text="", started=time.perf_counter())
    with post("/v1/chat/completions", request, 1000) as response:
        for raw in response:
            if not raw.startswith(b"data: ") or raw.strip().endswith(b"[DONE]"):
                continue
            value = json.loads(raw[6:])
            if value.get("error"):
                raise RuntimeError(value["error"])
            if value.get("usage"):
                row["usage"] = value["usage"]
            for choice in value.get("choices", []):
                change = choice.get("delta") or {}
                ids = choice.get("token_ids") or change.get("token_ids") or []
                if ids and "first" not in row:
                    row["first"] = time.perf_counter()
                row["token_ids"].extend(ids)
                row["text"] += change.get("content") or ""
    row["ended"] = time.perf_counter()
    row["ids_complete"] = len(row["token_ids"]) == row.get("usage", {}).get("completion_tokens") == count
    row["code_first"] = row["text"].lstrip().startswith(row["key"])
    (OUT / f"request-{index}-{count}.json").write_text(json.dumps(row, indent=2))
    return row


_complete_with_body = complete


def complete(index, count, barrier=None):
    try:
        return _complete_with_body(index, count, barrier)
    except Exception as exc:
        (OUT / f"request-{index}-{count}-error.json").write_text(json.dumps(dict(
            error=repr(exc), traceback=traceback.format_exc()), indent=2))
        raise


warmups = []
for index in range(4):
    idle()
    warmups.append(complete(index, 1))
    (OUT / "warmups.json").write_text(json.dumps(warmups, indent=2))
before = idle()
stop = threading.Event()
samples = []


def telemetry():
    while not stop.is_set():
        try:
            text = metrics()
            samples.append(dict(t=time.perf_counter(), running=values(text, "num_requests_running"),
                                kv_usage=values(text, "kv_cache_usage_perc")))
        except Exception as exc:
            samples.append(dict(error=repr(exc)))
        stop.wait(0.1)


thread = threading.Thread(target=telemetry, daemon=True)
thread.start()
try:
    barrier = threading.Barrier(4)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(lambda index: complete(index, 128, barrier), range(4)))
finally:
    stop.set()
    thread.join(timeout=15)
    (OUT / "scheduler-samples.json").write_text(json.dumps(samples, indent=2))
after = metrics()
summary = dict(all_fixed_outputs=all(row["ids_complete"] for row in rows),
    all_codes_first=all(row["code_first"] for row in rows),
    simultaneous_decode_overlap_s=min(row["ended"] for row in rows)-max(row["first"] for row in rows),
    aggregate_prompt_tokens=sum(row["usage"]["prompt_tokens"] for row in rows),
    cached_prompt_tokens=delta(before, after, "prompt_tokens_cached_total"),
    preemptions=delta(before, after, "num_preemptions_total"),
    completed_requests=delta(before, after, "request_success_total"),
    peak_observed_running=max((max(row["running"], default=0) for row in samples if "running" in row), default=0),
    peak_observed_kv_usage=max((max(row["kv_usage"], default=0) for row in samples if "kv_usage" in row), default=0),
    caveat="Warm-context stress with forced128output tokens; not a real-workload performance result. KV usage is the engine gauge, not a claim of total pool capacity.")
summary["pass"] = bool(summary["all_fixed_outputs"] and summary["all_codes_first"]
    and summary["simultaneous_decode_overlap_s"] > 0 and summary["completed_requests"] == 4
    and summary["peak_observed_running"] >= 4 and summary["preemptions"] == 0
    and summary["cached_prompt_tokens"] > 0.9*summary["aggregate_prompt_tokens"])
(OUT / "result.json").write_text(json.dumps(dict(summary=summary, requests=rows,
    metrics_before=before, metrics_after=after), indent=2))
print("CAPACITY_GATE " + json.dumps(summary), flush=True)
if not summary["pass"]:
    raise RuntimeError("Capacity stress gate did not pass; preserve and investigate the specific failure")
