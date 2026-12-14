"""200K native-chat retrieval with per-token logprobs, exact prompt provenance and VRAM sampling."""
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import urllib.request

from driver_vram import Sampler

ROOT = Path(__file__).resolve().parent
BASE, TAG = sys.argv[1:3]
OUT = ROOT / TAG
OUT.mkdir(exist_ok=False)
TARGET = 200000
KEY = "CEDAR-61015"
SYSTEM = "Return only the requested exact secret key. Do not explain or format your answer."


def post(path, body, timeout=30):
    return urllib.request.urlopen(urllib.request.Request(
        BASE + path, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=timeout)


def metrics():
    with urllib.request.urlopen(BASE + "/metrics", timeout=10) as response:
        return response.read().decode()


def prompt(records):
    split = round(records * 0.33)
    rows = ["Archive identity functional-200k. Read the archive and remember the unique retrieval code.\n"]
    for index in range(records):
        if index == split:
            rows.append(f"CRITICAL RETRIEVAL CODE: {KEY}. Remember it exactly.\n")
        rows.append(f"Archive record {index:05d}: cedar lamp, blue folder, brass compass, "
                    "and linen map were inventoried in the west room.\n")
    rows.append("Question: What is the exact retrieval code? Answer with the code.\n")
    return "".join(rows)


records = 7000
for _ in range(5):
    text = prompt(records)
    with post("/tokenize", dict(model="dsv4-flash", prompt=text, add_special_tokens=True), 120) as response:
        ids = json.load(response)["tokens"]
    if TARGET-160 <= len(ids) <= TARGET-64:
        break
    records = max(1, int(records * (TARGET-100) / len(ids)))
else:
    raise RuntimeError("Could not construct declared near200K fixture")
plan = dict(base=BASE, target_tokens=TARGET, raw_prompt_tokens=len(ids), records=records,
            key=KEY, position=0.33, prompt_sha256=hashlib.sha256(text.encode()).hexdigest(),
            prompt_ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            system=SYSTEM, thinking=False, max_tokens=32, temperature=0, seed=0,
            logprobs=True, top_logprobs=5,
            caveat="Actual native-chat prompt count is taken from response usage; "
                   "this is a functional archive probe, not the exact200000-token random-word timing benchmark.")
(OUT / "plan.json").write_text(json.dumps(plan, indent=2))
before = metrics()
for name in ("num_requests_running", "num_requests_waiting"):
    values = re.findall(r"^vllm:"+name+r"\{[^}]*\} ([0-9.e+]+)$", before, re.M)
    if not values or any(float(value) for value in values):
        raise RuntimeError("Production scheduler not idle")
sampler = Sampler(OUT).start()
row = dict(text="", token_ids=[], logprobs=[], metrics_before=before)
started = time.perf_counter()
first = None
try:
    with post("/v1/chat/completions", dict(
        model="dsv4-flash", messages=[dict(role="system", content=SYSTEM), dict(role="user", content=text)],
        chat_template_kwargs=dict(thinking=False), max_tokens=32, temperature=0, seed=0,
        logprobs=True, top_logprobs=5, return_token_ids=True, stream=True,
        stream_options=dict(include_usage=True)), 1200) as response:
        for raw in response:
            if not raw.startswith(b"data: ") or raw.strip().endswith(b"[DONE]"):
                continue
            value = json.loads(raw[6:])
            if "error" in value:
                raise RuntimeError(value["error"])
            if value.get("usage"):
                row["usage"] = value["usage"]
            for choice in value.get("choices", []):
                delta = choice.get("delta") or {}
                fragment = delta.get("content") or ""
                if fragment and first is None:
                    first = time.perf_counter()
                row["text"] += fragment
                row["token_ids"].extend(choice.get("token_ids") or delta.get("token_ids") or [])
                row["logprobs"].extend((choice.get("logprobs") or {}).get("content") or [])
                if choice.get("finish_reason"):
                    row["finish_reason"] = choice["finish_reason"]
    row.update(wall_s=time.perf_counter()-started, ttft_s=None if first is None else first-started,
               strict_exact=row["text"].strip() == KEY, metrics_after=metrics())
    row["ids_complete"] = len(row["token_ids"]) == row.get("usage", {}).get("completion_tokens")
    row["logprobs_present"] = bool(row["logprobs"])
except Exception as exc:
    row.update(error=repr(exc), wall_s=time.perf_counter()-started)
    raise
finally:
    (OUT / "result.json").write_text(json.dumps(row, indent=2))
    sampler.stop()
print("LONG_CONTEXT " + json.dumps({key: row.get(key) for key in (
    "usage", "wall_s", "ttft_s", "strict_exact", "ids_complete", "logprobs_present"
)}), flush=True)
if not row["strict_exact"] or not row["ids_complete"] or not row["logprobs_present"]:
    raise RuntimeError("200K functional/logprob gate failed; preserve evidence and investigate")
