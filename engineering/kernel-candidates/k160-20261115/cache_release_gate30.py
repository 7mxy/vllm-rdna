"""Scope read-only worker memory sampling around existing qualification gates."""
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
mode,base,tag=sys.argv[1:4]
if mode not in ("native-200k","capacity") or not tag.startswith("register-a"):
    raise ValueError("Unrecognised owned memory qualification")
control=ROOT/tag/"cache-release-control.json"
with control.open("x") as stream:
    json.dump(dict(label=mode),stream)
try:
    script="long_context_gate.py" if mode=="native-200k" else "capacity_gate.py"
    subprocess.run([sys.executable,"-B",str(ROOT/script),base,tag+"-"+mode],check=True,
                   timeout=1300 if mode=="native-200k" else 1100)
finally:
    if control.exists() and json.loads(control.read_text())["label"]==mode:
        control.unlink()
