"""CPU/service-only audit of completed long decode; no inference or GPU context."""
import datetime
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import urllib.request

import psutil

ROOT = Path(__file__).resolve().parent
EXPERIMENT_FLAGS=("DSV4_KP_DENSE_2D","DSV4_HC_HEAD_DETERMINISTIC","DSV4_LP_OBSERVER",
    "DSV4_KP_PROFILE16","DSV4_KP_LEDGER16","DSV4_KP_CENSUS16","DSV4_KP_POST_CAPTURE_EMPTY_CACHE",
    "DSV4_KP_PROFILE","DSV4_KP_CENSUS")


def check_disabled_configuration(sources):
    """Absence is a configured default only, not proof of live proc visibility."""
    for source,values in sources.items():
        enabled={key:value for key,value in values.items() if key in EXPERIMENT_FLAGS and value not in (None,"","0")}
        if enabled:
            raise RuntimeError("Experimental configuration present in "+source+": "+repr(enabled))
    return True


def verify_j36():
    pid = int(subprocess.check_output(["systemctl", "--user", "show", "dsv4-c2", "-p", "MainPID", "--value"], text=True))
    workers = [p for p in psutil.Process(pid).children(recursive=True) if p.name().startswith("VLLM::Worker_TP")]
    if len(workers) != 4:
        raise RuntimeError("Four register-only restored J36 workers required")
    environments=[p.environ() for p in workers]
    manager=subprocess.check_output(["systemctl","--user","show-environment"],text=True)
    unit=subprocess.check_output(["systemctl","--user","show","dsv4-c2.service","-p","Environment","--value"],text=True)
    sources={"manager":dict(line.split("=",1) for line in manager.splitlines() if "=" in line and line.split("=",1)[0] in EXPERIMENT_FLAGS),
             "unit":dict(item.split("=",1) for item in shlex.split(unit) if "=" in item and item.split("=",1)[0] in EXPERIMENT_FLAGS),
             "main_process":{key:psutil.Process(pid).environ().get(key) for key in EXPERIMENT_FLAGS}}
    sources.update({"worker_proc_"+str(p.pid):{key:env.get(key) for key in EXPERIMENT_FLAGS} for p,env in zip(workers,environments)})
    check_disabled_configuration(sources)
    for p in workers:
        if any(any(name in mapping.path for name in ("kp_dense_2d","kp_dense_pair")) for mapping in p.memory_maps()):
            raise RuntimeError("Experimental dense GPU library loaded in production")
    boot = max(Path("/opt/deepseek-v41/build-history/rocm10/phase-c2/j16-prod/arm").glob("boot-*-"+str(pid)), key=lambda p:p.stat().st_mtime)
    markers = [json.loads((boot/("register-mm-"+str(p.pid)+".json")).read_text()) for p in workers]
    if any(x["sha256"] != "65c395b1b4b11950f41cd74331549174692f3b6c9e7750a4f08a792c52a1d289"
           or not x["checked"] or x["mismatches"] for x in markers):
        raise RuntimeError("J36 worker seal/selfcheck failure")
    if hashlib.sha256(Path("/opt/deepseek-v41/build-history/rocm10/phase-c2/serve_c2_j36_register.sh").read_bytes()).hexdigest() != "f2e1514b5d5da718392542a9899309ccd1938c2d84dd68e5c51a36f5ed57e537":
        raise RuntimeError("Production launcher changed")
    with urllib.request.urlopen("http://gitea.invalid/health", timeout=10) as response:
        if response.status != 200:
            raise RuntimeError("LAN health failure")
    with urllib.request.urlopen("http://gitea.invalid/v1/models", timeout=10) as response:
        models = json.load(response)
    if not any(x["id"] == "dsv4-flash" and x["max_model_len"] == 204800 for x in models["data"]):
        raise RuntimeError("Model/context changed")
    return dict(main_pid=pid, worker_pids=[p.pid for p in workers], boot=str(boot), markers=markers, lan_health=200,
                experimental_flags_absent=True if all(environments) else None,
                experimental_configuration_disabled=True,
                worker_proc_environment_available=[bool(env) for env in environments],
                flag_verification_note="Sealed launcher/library and configured defaults verified; empty worker proc-environ is UNKNOWN, not evidence of runtime flag absence (setproctitle relocation)",
                relevant_configured_flags=sources)


def metric_delta(row, name):
    pattern = r"^vllm:"+name+r"\{[^}]*\} ([0-9.e+]+)$"
    return sum(map(float,re.findall(pattern,row["metrics_after"],re.M)))-sum(map(float,re.findall(pattern,row["metrics_before"],re.M)))


def main():
    tag = sys.argv[1]
    if not re.fullmatch(r"register-a[0-9]+", tag):
        raise ValueError("Invalid evidence tag")
    out = ROOT/tag
    report = dict(tag=tag, utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), errors=[], long_decode=[], matched=[])
    try:
        report["production"] = verify_j36()
        for target in (59000,131072,200000):
            folder = out/"long-decode"/str(target)
            plan = json.loads((folder/"plan.json").read_text())
            row = json.loads((folder/"result.json").read_text())
            counts = {name:metric_delta(row,name) for name in ("prompt_tokens_cached_total","request_success_total","num_preemptions_total")}
            if counts != dict(prompt_tokens_cached_total=0.,request_success_total=1.,num_preemptions_total=0.):
                raise RuntimeError("Long-decode cache/accounting failure: "+str(target))
            if len(row["token_ids"]) != row["usage"]["completion_tokens"] or sum(n for _,n in row["events"]) != len(row["token_ids"]):
                raise RuntimeError("Incomplete long-decode token accounting")
            if not row["sustained_sample"] or row["usage"]["prompt_tokens"]+512 > 204800:
                raise RuntimeError("Insufficient sustained sample/context violation")
            report["long_decode"].append(dict(target_tokens=target, usage=row["usage"], ttft_s=row["ttft_s"],
                decode_tok_s=row["decode_tok_s"], decode_seconds=row["decode_seconds"], finish_reason=row["finish_reason"],
                ids_sha256=hashlib.sha256(json.dumps(row["token_ids"]).encode()).hexdigest(),
                plan=plan, metric_deltas=counts))
        for repeat in range(3):
            matched = json.loads((out/("matched-r"+str(repeat)+".json")).read_text())
            for run in matched["runs"]:
                if not run["uncontaminated_request_accounting"]:
                    raise RuntimeError("Matched decode contaminated")
                report["matched"].append(dict(repeat=repeat, concurrency=run["concurrency"],
                    wall_rate=run["aggregate_wall_tok_s"], mean_request_rate=run["mean_request_decode_tok_s"],
                    steady_overlap=run["steady_overlap"], acceptance=run["acceptance_delta"],
                    max_event_gaps=[max(b[0]-a[0] for a,b in zip(r["events"],r["events"][1:])) for r in run["requests"]]))
        log = (ROOT/("long-decode-"+tag.removeprefix("register-")+".log")).read_text()
        if "CANDIDATE_TESTS_COMPLETED" not in log or "CANDIDATE_OWNED_TREE_CLEANED" not in log:
            raise RuntimeError("Completion/cleanup proof missing")
    except Exception as exc:
        report["errors"].append(repr(exc))
    report["passed"] = not report["errors"]
    with (ROOT/(tag+"-long-decode-audit.json")).open("x") as stream:
        json.dump(report,stream,indent=2)
    print(json.dumps({k:report[k] for k in ("passed","errors","long_decode","matched")}))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
