"""Discriminate truncation/raw continuation from real59K native-chat retrieval."""
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
BASE, TAG = sys.argv[1:3]
OUT = ROOT / TAG
OUT.mkdir(exist_ok=False)
fixture_path = Path("/opt/deepseek-v41/historical-projects/dsv4-firstdiv-control-fix/dsv4-qual-20261103/TOPK-MODEL-FIXTURES.json")
items = {item["key"]: item for item in json.loads(fixture_path.read_text())["items"]}
frozen = {row["key"]: row for row in json.loads((ROOT / "baseline-cold2/natural.json").read_text())}
plan = dict(
    base=BASE, fixture=str(fixture_path), fixture_sha256=hashlib.sha256(fixture_path.read_bytes()).hexdigest(),
    original_payload_unchanged=True, control="baseline-cold2/natural.json",
    cases=[dict(mode=mode, key=key, max_tokens=limit) for mode, key, limit in (
        ("raw", "ORCHARD-71539", 512), ("chat", "MERIDIAN-48271", 64),
        ("chat", "ORCHARD-71539", 64))],
    chat_system="Return only the requested exact secret key. Do not explain or format your answer.",
    chat_thinking=False, temperature=0, seed=0,
    safeguards="Idle scheduler required before each request. No server flags or model sources changed."
)
(OUT / "plan.json").write_text(json.dumps(plan, indent=2))
if sys.argv[3:] == ["--chat-only"]:
    plan["cases"] = [case for case in plan["cases"] if case["mode"] == "chat"]
    (OUT / "plan.json").write_text(json.dumps(plan, indent=2))
results = []


def scrape():
    with urllib.request.urlopen(BASE + "/metrics", timeout=10) as response:
        return response.read().decode()


for case in plan["cases"]:
    mode, key, limit = case["mode"], case["key"], case["max_tokens"]
    before = scrape()
    for name in ("num_requests_running", "num_requests_waiting"):
        samples = re.findall(r"^vllm:"+name+r"\{[^}]*\} ([0-9.e+]+)$", before, re.M)
        if not samples or any(float(value) for value in samples):
            raise RuntimeError("Production scheduler busy; refuse overlapping diagnostic")
    item = items[key]
    body = dict(model="dsv4-flash", max_tokens=limit, temperature=0, seed=0,
                stream=True, stream_options=dict(include_usage=True), return_token_ids=True)
    if mode == "raw":
        body["prompt"] = item["prompt"]
        endpoint = "/v1/completions"
    else:
        body.update(messages=[dict(role="system", content=plan["chat_system"]),
                              dict(role="user", content=item["prompt"])],
                    chat_template_kwargs=dict(thinking=False))
        endpoint = "/v1/chat/completions"
    row = dict(**case, endpoint=endpoint, prompt_sha256=hashlib.sha256(item["prompt"].encode()).hexdigest(),
               metrics_before=before, token_ids=[], text="", reasoning="", first_key_seen_by_output_token=None)
    req = urllib.request.Request(BASE + endpoint, json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=900) as response:
            for raw in response:
                if not raw.startswith(b"data: ") or raw.strip().endswith(b"[DONE]"):
                    continue
                obj = json.loads(raw[6:])
                if "error" in obj:
                    raise RuntimeError(obj["error"])
                if obj.get("usage"):
                    row["usage"] = obj["usage"]
                for choice in obj.get("choices", []):
                    delta = choice.get("delta") or {}
                    row["token_ids"].extend(choice.get("token_ids") or delta.get("token_ids") or [])
                    row["text"] += (choice.get("text") or "") if mode == "raw" else (delta.get("content") or "")
                    row["reasoning"] += delta.get("reasoning") or delta.get("reasoning_content") or ""
                    if choice.get("finish_reason"):
                        row["finish_reason"] = choice["finish_reason"]
                    if key in row["text"] and row["first_key_seen_by_output_token"] is None:
                        row["first_key_seen_by_output_token"] = len(row["token_ids"])
        row["wall_s"] = time.perf_counter()-started
        row["recovered"] = key in row["text"]
        row["strict_exact"] = row["text"].strip() == key
        row["ids_complete"] = len(row["token_ids"]) == row.get("usage", {}).get("completion_tokens")
        row["prefix64_matches_failed_baseline"] = row["token_ids"][:64] == frozen[key]["token_ids"]
        row["supports_truncation_on_same_trajectory"] = bool(
            mode == "raw" and row["prefix64_matches_failed_baseline"] and row["recovered"]
            and row["first_key_seen_by_output_token"] > 64)
        row["metrics_after"] = scrape()
    except Exception as exc:
        row.update(operational_error=repr(exc), wall_s=time.perf_counter()-started)
        results.append(row)
        (OUT / "results.json").write_text(json.dumps(results, indent=2))
        raise
    results.append(row)
    (OUT / "results.json").write_text(json.dumps(results, indent=2))
    print("RETRIEVAL_PROTOCOL " + json.dumps({name: row.get(name) for name in (
        "mode", "key", "max_tokens", "usage", "wall_s", "recovered", "strict_exact",
        "prefix64_matches_failed_baseline", "first_key_seen_by_output_token",
        "supports_truncation_on_same_trajectory", "ids_complete"
    )}), flush=True)
    if not row["ids_complete"]:
        raise RuntimeError("Incomplete token accounting; do not classify test")

summary = dict(
    chat_59k_strict_pass=all(row["strict_exact"] for row in results if row["mode"] == "chat"),
    same_trajectory_truncation_demonstrated=any(row["supports_truncation_on_same_trajectory"] for row in results),
    historical_raw_failure_preserved=True,
    caveat="One diagnostic pass is not repeated/cold-start/concurrency qualification; short chat references are not substituted for59K."
)
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))
print("RETRIEVAL_PROTOCOL_SUMMARY " + json.dumps(summary), flush=True)
