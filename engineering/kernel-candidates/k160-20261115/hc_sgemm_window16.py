"""New bounded isolated HC gate replay; restoration is independently invocation-owned."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
import urllib.request

ROOT=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument("tag")
parser.add_argument("--prepare-only",action="store_true")
args=parser.parse_args()
if not re.fullmatch(r"register-a[0-9]+",args.tag):
    raise ValueError("Invalid owned tag")
source=ROOT/"isolated_hc_sgemm16.py"
compile(source.read_text(),str(source),"exec")
if args.prepare_only:
    with (ROOT/(args.tag+"-prepare.json")).open("x") as stream:
        json.dump(dict(script_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),gpu=0,
            gpu_seconds=300,restoration="Independent invocation-owned ExecStopPost",model_load=False),stream,indent=2)
    print("HC_SGEMM_ISOLATED prepare passed; no GPU initialisation")
    raise SystemExit(0)
if not os.environ.get("INVOCATION_ID"):
    raise RuntimeError("Systemd invocation required")
ownership=ROOT/(args.tag+"-ownership.json")
state=dict(invocation_id=os.environ["INVOCATION_ID"],stopped_by_this_run=False)
with ownership.open("x") as stream:
    json.dump(state,stream,indent=2)
subprocess.run(["/bin/bash","/opt/deepseek-v41/splitk/j115_admission_gate.sh","k160-hc-sgemm-"+args.tag],check=True,timeout=30)
with urllib.request.urlopen("http://127.0.0.1:18320/metrics",timeout=10) as response:
    metrics=response.read().decode()
for name in ("num_requests_running","num_requests_waiting"):
    values=re.findall(r"^vllm:"+name+r"\{[^}]*\} ([0-9.e+]+)$",metrics,re.M)
    if not values or any(float(value) for value in values):
        raise RuntimeError("Production request active; refusing GPU window")
state["stopped_by_this_run"]=True
ownership.write_text(json.dumps(state,indent=2))
subprocess.run(["systemctl","--user","stop","dsv4-c2"],check=True,timeout=120)
for _ in range(60):
    if not list(Path("/sys/class/kfd/kfd/proc").iterdir()):
        break
    time.sleep(2)
else:
    raise RuntimeError("KFD did not drain; refusing foreign owner interruption")
launcher=Path("/opt/deepseek-v41/build-history/rocm10/phase-c2/serve_c2_j36_register.sh").read_text()
ldp=re.search(r"^\s*LD_LIBRARY_PATH=([^\s]+)",launcher,re.M).group(1)
command=["timeout","--kill-after=10","300","flock","--nonblock","/tmp/dsv4-v620-performance.lock",
    "env","-i","HOME=/opt/deepseek-v41/host","PATH=/usr/bin:/bin","LD_LIBRARY_PATH="+ldp,"HIP_VISIBLE_DEVICES=0",
    "GPU_MAX_HW_QUEUES=2","OMP_NUM_THREADS=4","PYTHONDONTWRITEBYTECODE=1","TORCH_BLAS_PREFER_HIPBLASLT=0",
    "HSA_FORCE_FINE_GRAIN_PCIE=1","/opt/deepseek-v41/venv/bin/python","-B",str(source)]
print("HC_SGEMM_ISOLATED GPU0 native BLAS before/deterministic/after",flush=True)
result=subprocess.run(command,timeout=330)
raise SystemExit(result.returncode)
