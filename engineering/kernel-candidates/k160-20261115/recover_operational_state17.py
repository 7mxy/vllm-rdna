"""Read-only recovery: service/worker evidence, GPU owners, memory and requests.

No inference request, GPU context, lock acquisition, restart or environment
mutation. Only relevant flag names are persisted; never dump full environments.
"""
import datetime
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import urllib.request
import psutil
from audit_long_decode16 import verify_j36

ROOT=Path(__file__).resolve().parent
FLAGS=("DSV4_KP_MM_REGISTER","DSV4_KP_DENSE_2D","DSV4_HC_HEAD_DETERMINISTIC","DSV4_KP_POST_CAPTURE_EMPTY_CACHE",
       "DSV4_KP_PROFILE16","DSV4_KP_LEDGER16","DSV4_KP_CENSUS16","DSV4_LP_OBSERVER","DSV4_KP_PROFILE","DSV4_KP_CENSUS")
report=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),read_only=True,errors=[])
try:
    report["sealed_production"]=verify_j36()
    parent=psutil.Process(report["sealed_production"]["main_pid"])
    owned={parent.pid}|{child.pid for child in parent.children(recursive=True)}
    kfd=Path("/sys/class/kfd/kfd/proc")
    gpu_pids={int(path.name) for path in kfd.iterdir() if path.name.isdigit()}
    report["gpu_owner_pids"]=sorted(gpu_pids)
    report["foreign_gpu_owner_pids"]=sorted(gpu_pids-owned)
    report["workers_proc_environment"]=[]
    for pid in report["sealed_production"]["worker_pids"]:
        process=psutil.Process(pid)
        environment=process.environ()
        maps=process.memory_maps()
        report["workers_proc_environment"].append(dict(pid=pid,name=process.name(),environment_key_count=len(environment),
            relevant_flags={key:environment.get(key) for key in FLAGS},
            absent_flags_are_unknown=True,
            relevant_gpu_libraries=sorted({item.path for item in maps if any(name in item.path for name in
                ("kp_mm_register","kp_dense_2d","kp_dense_pair"))})))
    with urllib.request.urlopen("http://gitea.invalid/metrics",timeout=10) as response:
        metrics=response.read().decode()
    counters={}
    for name in ("num_requests_running","num_requests_waiting","kv_cache_usage_perc"):
        values=re.findall(r"^vllm:"+name+r"\{[^}]*\} ([0-9.e+]+)$",metrics,re.M)
        if not values:
            raise RuntimeError("Missing scheduler metric "+name)
        counters[name]=list(map(float,values))
    report["scheduler"]=counters
    report["idle"]=not any(counters["num_requests_running"]+counters["num_requests_waiting"])
    units=subprocess.check_output(["systemctl","--user","list-units","--all","--no-legend","--plain","dsv4-k160-*.service"],text=True)
    report["experiment_units"]=units.splitlines()
    report["active_experiment_units"]=[line for line in units.splitlines() if re.search(r"\s(?:active|activating|deactivating)\s",line)]
    report["performance_lock"]=subprocess.check_output(["lslocks","--noheadings","--output","PID,COMMAND,MODE,PATH","--notruncate"],text=True).splitlines()
    report["performance_lock"]=[line for line in report["performance_lock"] if "dsv4-v620-performance.lock" in line or "dsv4-c2-service-restore" in line]
    manager=subprocess.check_output(["systemctl","--user","show-environment"],text=True)
    report["manager_relevant_flags"]={line.split("=",1)[0]:line.split("=",1)[1] for line in manager.splitlines() if line.split("=",1)[0] in FLAGS}
    unit_env=subprocess.check_output(["systemctl","--user","show","dsv4-c2.service","-p","Environment","--value"],text=True)
    report["unit_relevant_flags"]={item.split("=",1)[0]:item.split("=",1)[1] for item in shlex.split(unit_env) if item.split("=",1)[0] in FLAGS}
    report["main_process_relevant_flags"]={key:parent.environ().get(key) for key in FLAGS}
    report["gpu_memory_sysfs"]=[]
    for card in sorted(Path("/sys/class/drm").glob("card[0-9]*")):
        device=card/"device"
        total=device/"mem_info_vram_total"
        used=device/"mem_info_vram_used"
        if total.exists() and used.exists():
            a,b=int(total.read_text()),int(used.read_text())
            report["gpu_memory_sysfs"].append(dict(card=card.name,total_bytes=a,used_bytes=b,reported_free_bytes=a-b))
    if report["foreign_gpu_owner_pids"] or report["active_experiment_units"]:
        raise RuntimeError("Foreign GPU owner or active experiment; no GPU window permitted")
except Exception as exc:
    report["errors"].append(repr(exc))
report["readiness_checks_pass"]=not report["errors"]
with (ROOT/"RESUME-OPERATIONAL-STATE-20261117.json").open("x") as stream:
    json.dump(report,stream,indent=2)
print(json.dumps({key:report.get(key) for key in ("readiness_checks_pass","errors","idle","scheduler","foreign_gpu_owner_pids",
    "active_experiment_units","performance_lock","manager_relevant_flags","unit_relevant_flags","workers_proc_environment","gpu_memory_sysfs")}))
raise SystemExit(0 if report["readiness_checks_pass"] else 1)
