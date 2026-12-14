"""Bounded stop/drain/lock/run window; systemd ExecStopPost owns restoration."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
VENV = "/opt/deepseek-v41/venv"
test_script = sys.argv[1] if len(sys.argv) > 1 else "validate_register.py"
if test_script not in ("validate_register.py", "validate_register_a2.py", "validate_dense_pair.py", "validate_dense_2d.py"):
    raise ValueError("Unrecognised isolated validation script")
state_path = ROOT / (Path(test_script).stem+"-window-state.json")
state = dict(invocation_id=os.environ.get("INVOCATION_ID"),stopped_by_this_run=False,test_script=test_script)
state_path.write_text(json.dumps(state,indent=2))
subprocess.run(["/bin/bash", "/opt/deepseek-v41/splitk/j115_admission_gate.sh",
                "k160-" + Path(test_script).stem], check=True, timeout=30)
with urllib.request.urlopen("http://127.0.0.1:18320/metrics", timeout=10) as response:
    text = response.read().decode()
for name in ("num_requests_running", "num_requests_waiting"):
    values = re.findall(r"^vllm:" + name + r"\{[^}]*\} ([0-9.e+]+)$", text, re.M)
    if not values or any(float(value) for value in values):
        raise RuntimeError("Production has an active request; refusing window")
state["stopped_by_this_run"] = True
state_path.write_text(json.dumps(state,indent=2))
subprocess.run(["systemctl", "--user", "stop", "dsv4-c2"], check=True, timeout=120)
for _ in range(60):
    if not list(Path("/sys/class/kfd/kfd/proc").iterdir()):
        break
    time.sleep(2)
else:
    raise RuntimeError("KFD did not drain; refusing GPU experiment")
launcher = Path("/opt/deepseek-v41/build-history/rocm10/phase-c2/serve_c2_j35.sh").read_text()
ldp = re.search(r"^\s*LD_LIBRARY_PATH=([^\s]+)", launcher, re.M).group(1)
gpu_seconds = 600 if test_script in ("validate_dense_pair.py","validate_dense_2d.py") else 300
command = ["timeout", "--kill-after=10", str(gpu_seconds), "flock", "--nonblock",
           "/tmp/dsv4-v620-performance.lock", "env", "-i", "HOME=/opt/deepseek-v41/host",
           "PATH=/usr/bin:/bin", "LD_LIBRARY_PATH=" + ldp,
            "HIP_VISIBLE_DEVICES=0", "GPU_MAX_HW_QUEUES=2",
            "PYTHONPATH=/opt/deepseek-v41/model-storage/dsv4-j35-runtime", "OMP_NUM_THREADS=4",
            "VLLM_LOGGING_LEVEL=WARNING", "VLLM_ROCM_USE_AITER=0",
            "TORCH_BLAS_PREFER_HIPBLASLT=0", "HSA_FORCE_FINE_GRAIN_PCIE=1",
           "PYTHONDONTWRITEBYTECODE=1", VENV + "/bin/python", "-B",
           str(ROOT / test_script)]
print("WINDOW GPU 0 isolated register candidate " + test_script, flush=True)
result = subprocess.run(command, timeout=gpu_seconds+30)
print("WINDOW microbench exit=" + str(result.returncode), flush=True)
raise SystemExit(result.returncode)
