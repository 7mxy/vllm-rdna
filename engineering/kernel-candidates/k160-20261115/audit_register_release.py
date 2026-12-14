"""Final evidence gate for the qualified register-only change, not the dense prototype."""
import datetime
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
ARM = ROOT / "register-a5"
issues = []


def load(path):
    return json.loads(path.read_text())


def require(condition, label):
    if not condition:
        issues.append(label)


def delta(record, name):
    pattern = r"^vllm:"+name+r"\{[^}]*\} ([0-9.e+]+)$"
    return sum(map(float,re.findall(pattern,record["metrics_after"],re.M)))-sum(
        map(float,re.findall(pattern,record["metrics_before"],re.M)))


seals = load(ARM / "source-seals.json")
for name, expected in seals.items():
    require(hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == expected, "Source seal changed: "+name)
require(load(ROOT/"REGISTER-A2-DEVICE-CODE-COMPARISON.json")["gpu_machine_code_identical"], "Device code identity")
isolated = load(ROOT/"register-a2-isolated/summary.json")
require(isolated["all_exact"] and isolated["aligned_cases"] == 240 and isolated["offset_cases"] == 108
        and isolated["hooked_graph_exact"], "Isolated numerical/offset/graph tests")
require(load(ROOT/"register-a5-teacher59k/comparison.json")["all_exact"], "59K teacher bits")
long = load(ROOT/"register-a5-native-200k-vs-200k-reference.json")
for key in ("identical_input_and_sampling","both_strict_exact","token_ids_equal",
            "generated_token_logprob_fp32_bits_equal","ordered_top5_fp32_bits_equal"):
    require(long[key], "200K comparison: "+key)
prefill = []
for count in (8192,32768,59000,131072,200000):
    old = load(ROOT/f"j35-prefill-{count}.json")
    new = load(ARM/"prefill"/f"register-a5-prefill-{count}.json")
    exact_input = old["prompt_ids_sha256"] == new["prompt_ids_sha256"]
    cached = delta(new,"prompt_tokens_cached_total")
    complete = delta(new,"request_success_total")
    preempted = delta(new,"num_preemptions_total")
    require(exact_input and cached == 0 and complete == 1 and preempted == 0, f"Prefill protocol/accounting {count}")
    prefill.append(dict(tokens=count,control_tok_s=old["prefill_tok_s"],candidate_tok_s=new["prefill_tok_s"],
        delta_pct=100*(new["prefill_tok_s"]/old["prefill_tok_s"]-1),identical_input=exact_input,
        cached_prompt_tokens=cached,completed_requests=complete,preemptions=preempted,
        raw_output_text_equal=old["output"] == new["output"]))
capacity = load(ROOT/"register-a5-capacity/result.json")["summary"]
require(capacity["pass"], "Mixed-context capacity")
require(load(ARM/"tools.json")["all_ok"], "Tool/streaming/result/plain checks")
markers = [load(path) for path in ARM.glob("register-mm-*.json")]
active = [value for value in markers if value["calls"]]
require(len(active) == 4, "Four active kernel workers")
for value in active:
    require(value["sha256"] == "65c395b1b4b11950f41cd74331549174692f3b6c9e7750a4f08a792c52a1d289"
            and value["mismatches"] == 0 and value["checked"] > 0 and value["capture_calls"] > 0,
            "Worker seal/selfcheck/capture marker")
memory = load(ARM/"driver-vram-summary.json")
require(memory["error"] is None and len(memory["sampled_driver_peaks"]) == 4, "Driver memory telemetry")
performance = load(ROOT/"BRACKETED-A5-PERFORMANCE.json")
require(performance["real"][0]["metrics"]["mean_request_decode_tok_s"]["delta_pct"] > 0, "Measured c1 improvement")
require(all(row["request_accounting"] for row in performance["real"]), "Benchmark request accounting")
require(all(rate >= 100 for rate in performance["synthetic"]["candidate"]["rates"]), "Synthetic100plus preservation")
report = dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), passed=not issues, issues=issues,
    kernel_library_sha256=seals["build-register-a2/kp_mm_register_a2.so"],
    hook_sha256=seals["register-a2-hook/kp_mm_stagger_hook.py"], prefill=prefill,
    capacity=capacity, worker_markers=active, driver_memory=memory, performance=performance,
    scope="Register-only candidate. Previous independent cold boots covered prefix-on/off, native59K and tools. "
          "Byte-identical device code bridges host alignment hardening; A5 rechecks actual new integration and200K.",
    limitations=["No c3 gain claimed; c4 causality is confounded by baseline scheduling/history variance.",
                 "Prefill differences are single-run observations, not a prefill speedup claim.",
                 "VRAM is sampled driver usage, not exact allocator-allocated/reserved peaks.",
                 "450K context and the separate dense prototype are not qualified by this report."],
    deployment_performed=False)
with (ROOT/"REGISTER-RELEASE-QUALIFICATION.json").open("x") as stream:
    json.dump(report,stream,indent=2)
print(json.dumps(dict(passed=report["passed"],issues=issues,prefill=prefill,active_workers=len(active))),flush=True)
if issues:
    raise RuntimeError("Do not deploy: qualification audit has unresolved items")
