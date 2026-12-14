"""Only restore C2 for a matching unit invocation that performed its authorised stop."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
tag = sys.argv[1]
if not re.fullmatch(r"register-a[0-9]+",tag):
    raise ValueError("Invalid dense window tag")
try:
    state = json.loads((ROOT/(tag+"-ownership.json")).read_text())
except (OSError,ValueError):
    state = {}
invocation = os.environ.get("INVOCATION_ID")
if invocation and state.get("invocation_id") == invocation and state.get("stopped_by_this_run"):
    subprocess.run(["/bin/bash","/opt/deepseek-v41/splitk/j11_restore_guard.sh",
                    "k160-dense-"+tag],check=True,timeout=1500)
else:
    print("DENSE_RESTORE no owned stop; preserving prior service state",flush=True)
