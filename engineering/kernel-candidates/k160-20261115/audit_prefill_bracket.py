"""Audit finished bracket inputs, accounting, output and restored production."""
import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import urllib.request

import psutil

ROOT = Path(__file__).resolve().parent
baseline, candidate = sys.argv[1:3]
if any(not re.fullmatch(r"register-a[0-9]+", value) for value in (baseline, candidate)):
    raise ValueError("Invalid evidence tags")
report = dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), baseline=baseline,
              candidate=candidate, promoted=False, errors=[], comparisons=[])


def load(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        report["errors"].append(message)


def deltas(row):
    result = {}
    for name in ("prompt_tokens_cached_total", "request_success_total", "num_preemptions_total"):
        pattern = r"^vllm:" + name + r"\{[^}]*\} ([0-9.e+]+)$"
        result[name] = sum(map(float, re.findall(pattern, row["metrics_after"], re.M))) - sum(
            map(float, re.findall(pattern, row["metrics_before"], re.M)))
    return result


try:
    pid = int(subprocess.check_output(["systemctl", "--user", "show", "dsv4-c2", "-p", "MainPID", "--value"], text=True))
    parent = psutil.Process(pid)
    workers = [p for p in parent.children(recursive=True) if p.name().startswith("VLLM::Worker_TP")]
    require(len(workers) == 4, "Four restored workers required")
    boot = max(Path("/opt/deepseek-v41/build-history/rocm10/phase-c2/j16-prod/arm").glob("boot-*-"+str(pid)), key=lambda p:p.stat().st_mtime)
    markers = [load(boot/("register-mm-"+str(p.pid)+".json")) for p in workers]
    require(all(x["sha256"] == "65c395b1b4b11950f41cd74331549174692f3b6c9e7750a4f08a792c52a1d289"
                and x["checked"] and not x["mismatches"] for x in markers), "Production worker seal/check failed")
    require(all(p.environ().get("DSV4_KP_DENSE_2D", "0") != "1" for p in workers), "Production candidate enabled")
    require(hashlib.sha256(Path("/opt/deepseek-v41/build-history/rocm10/phase-c2/serve_c2_j36_register.sh").read_bytes()).hexdigest()
            == "f2e1514b5d5da718392542a9899309ccd1938c2d84dd68e5c51a36f5ed57e537", "Launcher changed")
    with urllib.request.urlopen("http://gitea.invalid/health", timeout=10) as response:
        require(response.status == 200, "LAN unhealthy")
    with urllib.request.urlopen("http://gitea.invalid/v1/models", timeout=10) as response:
        models = json.load(response)
    require(any(x["id"] == "dsv4-flash" and x["max_model_len"] == 204800 for x in models["data"]), "Model/context changed")
    report["production"] = dict(main_pid=pid, worker_pids=[p.pid for p in workers], boot=str(boot),
                                markers=markers, lan_health=200, models=models)
    report["finished_arm_checks"] = {}
    for tag in (baseline, candidate):
        logpath = ROOT/("prefill-full-window.log" if tag == "register-a10" else "prefill-bracket-"+tag.removeprefix("register-")+".log")
        log = logpath.read_text()
        teacher = json.loads(next(line[len("TEACHER_GATE "):] for line in log.splitlines() if line.startswith("TEACHER_GATE ")))
        arm_markers = [load(p) for p in (ROOT/tag).glob("register-mm-*.json")]
        require(teacher["all_exact"], "Teacher mismatch: "+tag)
        require(len([x for x in arm_markers if x["calls"]]) == 4 and all(not x["mismatches"] for x in arm_markers), "Worker mismatch: "+tag)
        require("CANDIDATE_TESTS_COMPLETED" in log and "CANDIDATE_OWNED_TREE_CLEANED" in log, "Completion/cleanup missing: "+tag)
        report["finished_arm_checks"][tag] = dict(teacher=teacher, driver_memory=load(ROOT/tag/"driver-vram-summary.json"))
    for size in (8192, 32768, 59000, 131072, 200000):
        rows = [load(ROOT/tag/"prefill"/(tag+"-prefill-"+str(size)+".json")) for tag in (baseline, candidate)]
        require(rows[0]["prompt_ids_sha256"] == rows[1]["prompt_ids_sha256"], "Input hash differs: "+str(size))
        require(rows[0]["output"] == rows[1]["output"], "Output differs: "+str(size))
        accounting = [deltas(row) for row in rows]
        require(all(x == dict(prompt_tokens_cached_total=0., request_success_total=1., num_preemptions_total=0.)
                    for x in accounting), "Cache/accounting differs: "+str(size))
        require(all(row["usage"] == dict(prompt_tokens=size, completion_tokens=8, total_tokens=size+8) for row in rows),
                "Usage differs: "+str(size))
        report["comparisons"].append(dict(prompt_tokens=size, baseline_tok_s=rows[0]["prefill_tok_s"],
            candidate_tok_s=rows[1]["prefill_tok_s"], ratio=rows[1]["prefill_tok_s"]/rows[0]["prefill_tok_s"],
            input_output_equal=rows[0]["prompt_ids_sha256"] == rows[1]["prompt_ids_sha256"] and rows[0]["output"] == rows[1]["output"],
            accounting=accounting))
    report["interpretation"] = "Single cross-boot comparison; retain previous controls and require candidate repetition before promotion."
except Exception as exc:
    report["errors"].append(repr(exc))
report["passed"] = not report["errors"]
with (ROOT/(candidate+"-vs-"+baseline+"-prefill-audit.json")).open("x") as stream:
    json.dump(report, stream, indent=2)
print(json.dumps({k:report[k] for k in ("passed", "errors", "comparisons")}))
raise SystemExit(0 if report["passed"] else 1)
