"""Restore only if this unit invocation actually attempted the authorised production stop."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
name = sys.argv[1]
if name not in ("validate_register.py","validate_register_a2.py","validate_dense_pair.py","validate_dense_2d.py"):
    raise ValueError("Unknown isolated window")
path = ROOT / (Path(name).stem+"-window-state.json")
try:
    state = json.loads(path.read_text())
except (OSError,ValueError):
    state = {}
invocation = os.environ.get("INVOCATION_ID")
if not invocation or state.get("invocation_id") != invocation or not state.get("stopped_by_this_run"):
    print("ISOLATED_RESTORE no owned stop; preserve pre-existing service state",flush=True)
else:
    subprocess.run(["/bin/bash","/opt/deepseek-v41/splitk/j11_restore_guard.sh",
                    "k160-"+Path(name).stem],check=True,timeout=1500)
