"""Bounded locked API-only post-control; never stops or modifies production."""
import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import psutil

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "j36-warm-full-postcontrol-20261116"
OUT.mkdir(exist_ok=False)
report = {"utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
          "production_mutations": False, "status": "started", "commands": [],
          "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
try:
    with open("/tmp/dsv4-v620-performance.lock", "r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        subprocess.run(["/bin/bash", "/opt/deepseek-v41/splitk/j115_admission_gate.sh",
                        "k160-j36-postcontrol16"], check=True, timeout=30)
        pid = int(subprocess.check_output(["systemctl", "--user", "show", "dsv4-c2", "-p", "MainPID", "--value"], text=True))
        parent = psutil.Process(pid)
        owned = {pid} | {p.pid for p in parent.children(recursive=True)}
        kfd = {int(p.name) for p in Path("/sys/class/kfd/kfd/proc").iterdir() if p.name.isdigit()}
        if kfd - owned:
            raise RuntimeError("Foreign GPU owner: " + str(sorted(kfd - owned)))
        workers = [p for p in parent.children(recursive=True) if p.name().startswith("VLLM::Worker_TP")]
        if len(workers) != 4 or any(p.environ().get("DSV4_KP_DENSE_2D", "0") == "1" for p in workers):
            raise RuntimeError("Not four J36 register-only workers")
        report["main_pid"] = pid
        report["worker_pids"] = [p.pid for p in workers]
        commands = [
            ([sys.executable, "-B", str(ROOT / "prefill_warmup.py"), "http://127.0.0.1:18320",
              str(OUT / "warmup"), "j36-postcontrol16"], 300),
            ([sys.executable, "-B", str(ROOT / "prefill_baseline.py"), "http://127.0.0.1:18320",
              str(OUT / "prefill"), "j36-postcontrol16"], 1500),
        ]
        for command, budget in commands:
            subprocess.run(command, check=True, timeout=budget)
            report["commands"].append(dict(command=command, result="passed"))
        report["status"] = "completed"
except Exception as exc:
    report["status"] = "failed"
    report["error"] = repr(exc)
finally:
    report["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    with (OUT / "lifecycle.json").open("x") as stream:
        json.dump(report, stream, indent=2)
print(json.dumps(report), flush=True)
raise SystemExit(0 if report["status"] == "completed" else 1)
