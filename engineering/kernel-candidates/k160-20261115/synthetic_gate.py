"""Exact preserved stageh API workload, without importing server-side hooks."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import re
import sys
import urllib.request

ROOT = Path(__file__).resolve().parent
BASE, TAG = sys.argv[1:3]
OUT = ROOT / TAG
OUT.mkdir(exist_ok=False)
os.environ.update(HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="")
WORKLOAD = Path("/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-recovery-20261027/fast-correct-dspark-20261104/kernel-splitkstagedcomplete10/staged-profile-workload.json")
CLIENT = Path("/opt/deepseek-v41/splitk/stageh_dspark_client.py")
PHASE1 = Path("/opt/deepseek-v41/historical-projects/dsv4-fast-correct-dspark-20261104/phase1_benchmark.py")
workload = json.loads(WORKLOAD.read_text())
short = workload["short"]
if len(short) != 4 or any(not isinstance(ids, list) or not ids for ids in short):
    raise RuntimeError("Original synthetic workload structure changed")
(OUT / "provenance.json").write_text(json.dumps(dict(
    base=BASE, workload=str(WORKLOAD), workload_file_sha256=hashlib.sha256(WORKLOAD.read_bytes()).hexdigest(),
    canonical_workload_sha256=hashlib.sha256(json.dumps(workload, sort_keys=True).encode()).hexdigest(),
    short_prompt_ids_sha256=hashlib.sha256(json.dumps(short, sort_keys=True).encode()).hexdigest(),
    short_lengths=[len(ids) for ids in short],
    client_sha256=hashlib.sha256(CLIENT.read_bytes()).hexdigest(),
    complete_function_module_sha256=hashlib.sha256(PHASE1.read_bytes()).hexdigest(),
    flags=dict(temperature=0, seed=0, ignore_eos=True, max_tokens=128,
               warmup="four prompts8tokens each", stream=True, return_token_ids=True),
    metric="Aggregate512 output tokens divided by c4 wall time, including TTFT/prefill; not pure steady decode.",
    historical_context="101.8 reported on J32; new J35 reference must be measured. Historical eager scope string in client is not evidence of current live graph mode."
), indent=2))
os.environ.update(FAST_BASE=BASE, ARM_OUT=str(OUT), DSV4_PROFILE_WORKLOAD=str(WORKLOAD))


def metrics():
    with urllib.request.urlopen(BASE + "/metrics", timeout=10) as response:
        return response.read().decode()


def successful_requests(text):
    return sum(map(float, re.findall(r"^vllm:request_success_total\{[^}]*\} ([0-9.e+]+)$", text, re.M)))


before = metrics()
for name in ("num_requests_running", "num_requests_waiting"):
    values = re.findall(r"^vllm:"+name+r"\{[^}]*\} ([0-9.e+]+)$", before, re.M)
    if not values or any(float(value) for value in values):
        raise RuntimeError("Scheduler busy; refuse mixed synthetic benchmark")
# Dynamic client-module lookup does not run a sitecustomize from that directory.
sys.path.insert(0, str(PHASE1.parent))
runpy.run_path(str(CLIENT), run_name="__main__")
after = metrics()
(OUT / "request-accounting.json").write_text(json.dumps(dict(
    successful_request_delta=successful_requests(after)-successful_requests(before), expected=9,
    metrics_before=before, metrics_after=after,
), indent=2))
if successful_requests(after)-successful_requests(before) != 9:
    raise RuntimeError("Synthetic gate contaminated by other requests; retain evidence but do not qualify timing")
result = json.loads((OUT / "stageh-dspark-client.json").read_text())
c4 = result["results"]["c4"]["aggregate_tok_s"]
(OUT / "target-check.json").write_text(json.dumps(dict(
    synthetic_c4_aggregate_wall_tok_s=c4, meets_user_100plus_target=c4 >= 100,
    caveat="One run. Compare exact same workload, cache/scheduler settings and repeats; do not mislabel synthetic as real prompts."
), indent=2))
