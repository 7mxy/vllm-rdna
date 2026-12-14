"""Reuse the original 59K fixtures and teacher-forcing client without server edits."""
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
BASE, TAG = sys.argv[1:3]
OUT = ROOT / TAG
resume_tf = sys.argv[3:] == ["--resume-tf"]
if not resume_tf:
    OUT.mkdir(exist_ok=False)
HISTORY = Path("/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-recovery-20261027/fast-correct-dspark-20261104/retrieval-j16ai1")
fixture_path = Path("/opt/deepseek-v41/historical-projects/dsv4-firstdiv-control-fix/dsv4-qual-20261103/TOPK-MODEL-FIXTURES.json")
fixture = json.loads(fixture_path.read_text())
reference = {r["key"]: r for r in (json.loads(line) for line in (HISTORY / "natural-attempts.jsonl").read_text().splitlines())}
results = json.loads((OUT / "natural.json").read_text()) if resume_tf else []
if resume_tf and (len(results) != 2 or any(
        not row.get("token_ids") or row["usage"]["prompt_tokens"] != 58996 for row in results)):
    raise RuntimeError("Cannot resume incomplete or operationally invalid natural reference")
for item in ([] if resume_tf else fixture["items"]):
    body = dict(model="dsv4-flash", prompt=item["prompt"], max_tokens=64,
                temperature=0, return_token_ids=True)
    req = urllib.request.Request(BASE + "/v1/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=900) as response:
        value = json.load(response)
    choice = value["choices"][0]
    ids = choice.get("token_ids")
    text = choice["text"]
    row = dict(key=item["key"], prompt_sha256=hashlib.sha256(item["prompt"].encode()).hexdigest(),
               token_ids=ids, text=text, usage=value["usage"], wall_s=time.perf_counter()-started,
               historical_ids_equal=ids == reference[item["key"]]["token_ids"],
               recovered=item["key"] in text)
    results.append(row)
    with (OUT / "natural.json").open("w") as stream:
        json.dump(results, stream, indent=2)
    print("RETRIEVAL " + json.dumps({k: row[k] for k in ("key", "usage", "wall_s", "historical_ids_equal", "recovered")}), flush=True)
    if ids is None or value["usage"]["prompt_tokens"] != 58996:
        raise RuntimeError("Missing token histories or wrong prompt length")

env = dict(os.environ, ARM_OUT=str(OUT), FAST_BASE=BASE, PYTHONDONTWRITEBYTECODE="1")
subprocess.run([sys.executable, "-B", "/opt/deepseek-v41/splitk/stagej17_tf_client.py"],
               env=env, check=True, timeout=1600)
tf = json.loads((OUT / "j17-tf.json").read_text())
old = json.loads((HISTORY / "j17-tf.json").read_text())


def bits(value):
    return struct.pack("!f", value).hex()


comparison = {}
for key, record in tf["results"].items():
    a, b = record["positions"], old["results"][key]["positions"]
    comparison[key] = dict(
        positions=len(a), lengths_equal=len(a) == len(b),
        historical_ref_logprob_bits_equal=len(a) == len(b) and all(
            x["ref_token"] == y["ref_token"] and bits(x["ref_logprob"]) == bits(y["ref_logprob"])
            for x, y in zip(a, b)),
        historical_topk_bits_equal=len(a) == len(b) and all(
            [(t, bits(lp)) for t, lp in x["top"]] == [(t, bits(lp)) for t, lp in y["top"]]
            for x, y in zip(a, b)),
    )
with (OUT / "historical-comparison.json").open("x") as stream:
    json.dump(comparison, stream, indent=2)
print("TF_COMPARISON " + json.dumps(comparison), flush=True)

baseline_path = ROOT / "baseline-cold2"
if TAG != "baseline-cold2" and (baseline_path / "j17-tf.json").exists():
    baseline_tf = json.loads((baseline_path / "j17-tf.json").read_text())
    baseline_natural = {r["key"]: r for r in json.loads((baseline_path / "natural.json").read_text())}
    current = {}
    for row in results:
        key = row["key"]
        a = tf["results"][key]["positions"]
        b = baseline_tf["results"][key]["positions"]
        current[key] = dict(
            token_ids_equal=row["token_ids"] == baseline_natural[key]["token_ids"],
            candidate_recovered=row["recovered"], baseline_recovered=baseline_natural[key]["recovered"],
            positions=len(a),
            ref_logprob_bits_equal=len(a) == len(b) and all(
                x["ref_token"] == y["ref_token"] and bits(x["ref_logprob"]) == bits(y["ref_logprob"])
                for x, y in zip(a, b)),
            topk_bits_equal=len(a) == len(b) and all(
                [(t, bits(lp)) for t, lp in x["top"]] == [(t, bits(lp)) for t, lp in y["top"]]
                for x, y in zip(a, b)),
        )
    with (OUT / "current-baseline-comparison.json").open("x") as stream:
        json.dump(current, stream, indent=2)
    print("CURRENT_BASELINE_COMPARISON " + json.dumps(current), flush=True)
