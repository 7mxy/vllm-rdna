"""Read-only service/evidence audit; no GPU contexts or inference requests."""
import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess
import urllib.request

import psutil

ROOT = Path(__file__).resolve().parent
report = {"utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
          "promoted": False, "errors": []}


def load(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        report["errors"].append(message)


def delta(row, name):
    pattern = r"^vllm:" + name + r"\{[^}]*\} ([0-9.e+]+)$"
    return sum(map(float, re.findall(pattern, row["metrics_after"], re.M))) - sum(
        map(float, re.findall(pattern, row["metrics_before"], re.M)))


try:
    state = subprocess.check_output(["systemctl", "--user", "show", "dsv4-c2",
                                     "-p", "MainPID", "--value"], text=True)
    parent = psutil.Process(int(state.strip()))
    workers = [p for p in parent.children(recursive=True)
               if p.name().startswith("VLLM::Worker_TP")]
    require(len(workers) == 4, "Four production workers required")
    boot = max(Path("/opt/deepseek-v41/build-history/rocm10/phase-c2/j16-prod/arm").glob(
        "boot-*-" + str(parent.pid)), key=lambda p: p.stat().st_mtime)
    markers = [load(boot / ("register-mm-" + str(p.pid) + ".json")) for p in workers]
    require(all(x["sha256"] == "65c395b1b4b11950f41cd74331549174692f3b6c9e7750a4f08a792c52a1d289"
                and x["checked"] and not x["mismatches"] for x in markers), "J36 worker seal/selfcheck failure")
    require(all(p.environ().get("DSV4_KP_DENSE_2D", "0") != "1" for p in workers),
            "Unexpected candidate enabled in production")
    launcher = Path("/opt/deepseek-v41/build-history/rocm10/phase-c2/serve_c2_j36_register.sh")
    require(hashlib.sha256(launcher.read_bytes()).hexdigest() ==
            "f2e1514b5d5da718392542a9899309ccd1938c2d84dd68e5c51a36f5ed57e537", "Production launcher changed")
    with urllib.request.urlopen("http://gitea.invalid/health", timeout=10) as response:
        require(response.status == 200, "LAN health failed")
    with urllib.request.urlopen("http://gitea.invalid/v1/models", timeout=10) as response:
        models = json.load(response)
    require(any(x["id"] == "dsv4-flash" and x["max_model_len"] == 204800
                for x in models["data"]), "Production identity/context changed")
    report["production"] = dict(main_pid=parent.pid, worker_pids=[p.pid for p in workers],
                                boot=str(boot), markers=markers, models=models,
                                lan_health=200, dense_2d_enabled=False)
    near = load(ROOT / "register-a10-native-200k-vs-200k-reference.json")
    require(all(near[k] for k in ("identical_input_and_sampling", "both_strict_exact", "token_ids_equal",
        "generated_token_logprob_fp32_bits_equal", "ordered_top5_fp32_bits_equal")), "Near200K mismatch")
    report["near200k"] = near
    proofs = load(ROOT / "register-a10/large-row-install-proof.json")
    require(len(proofs) == 4 and all(x["checked"] and not x["mismatches"] for x in proofs), "Install proof failure")
    actual = [load(p) for p in (ROOT / "register-a10").glob("dense-2d-*.json")]
    actual = [x for x in actual if x["selected"] and x["checked"]]
    require(len(actual) == 4 and all(not x["mismatches"] for x in actual), "Actual-input proof failure")
    report["candidate_actual_worker_proofs"] = actual
    report["prefill"] = []
    for path in sorted((ROOT / "register-a10/prefill").glob("*.json")):
        row = load(path)
        summary = {k: row[k] for k in ("prompt_tokens", "prompt_ids_sha256", "prefill_tok_s", "ttft_s", "usage", "output")}
        summary["metric_deltas"] = {k: delta(row, k) for k in
            ("prompt_tokens_cached_total", "request_success_total", "num_preemptions_total")}
        require(summary["metric_deltas"] == dict(prompt_tokens_cached_total=0., request_success_total=1.,
                                                num_preemptions_total=0.), "Prefill accounting/cache failure")
        controls = []
        for folder in ("j36-prefill-control-20261116", "j36-warm-prefill-control-20261116"):
            for control in (ROOT / folder).glob("*-prefill-" + str(row["prompt_tokens"]) + ".json"):
                old = load(control)
                require(old["prompt_ids_sha256"] == row["prompt_ids_sha256"] and old["output"] == row["output"],
                        "Prefill control input/output mismatch")
                controls.append(dict(path=str(control), prefill_tok_s=old["prefill_tok_s"],
                                     ratio=row["prefill_tok_s"] / old["prefill_tok_s"]))
        summary["controls"] = controls
        report["prefill"].append(summary)
    report["driver_memory"] = load(ROOT / "register-a10/driver-vram-summary.json")
    log = (ROOT / "prefill-full-window.log").read_text()
    report["logged_gates"] = {}
    for prefix in ("TEACHER_GATE", "CAPACITY_GATE", "KP_TOOLS"):
        payload = next(line[len(prefix)+1:] for line in log.splitlines() if line.startswith(prefix + " "))
        report["logged_gates"][prefix] = json.loads(payload)
    require(report["logged_gates"]["TEACHER_GATE"]["all_exact"], "Teacher gate failure")
    require(report["logged_gates"]["CAPACITY_GATE"]["pass"], "Capacity gate failure")
    require(all(report["logged_gates"]["KP_TOOLS"].values()), "Tools failure")
    require("CANDIDATE_TESTS_COMPLETED" in log and "CANDIDATE_OWNED_TREE_CLEANED" in log, "Cleanup incomplete")
    report["performance_verdict"] = "Unpromoted; repeat warmed brackets, obtain matched long-prefill baseline, investigate 8K variation."
except Exception as exc:
    report["errors"].append(repr(exc))
report["passed"] = not report["errors"]
with (ROOT / "DENSE-A10-COMPLETED-AUDIT.json").open("x") as stream:
    json.dump(report, stream, indent=2)
print(json.dumps(dict(passed=report["passed"], errors=report["errors"],
                      production=report.get("production", {}).get("worker_pids"))))
raise SystemExit(0 if report["passed"] else 1)
