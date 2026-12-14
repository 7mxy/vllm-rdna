"""Observe the derived controller's actual production stop without modifying its reviewed source."""
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
tag = sys.argv[1]
if not re.fullmatch(r"register-a[0-9]+",tag):
    raise ValueError("Invalid dense window tag")
path = ROOT / (tag+"-ownership.json")
state = dict(invocation_id=os.environ.get("INVOCATION_ID"),stopped_by_this_run=False,
             wrapper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
path.write_text(json.dumps(state,indent=2))
original_run = subprocess.run


def owned_run(args,*rest,**kwargs):
    if isinstance(args,(list,tuple)) and list(args) == ["systemctl","--user","stop","dsv4-c2"]:
        state["stopped_by_this_run"] = True
        path.write_text(json.dumps(state,indent=2))
    return original_run(args,*rest,**kwargs)


subprocess.run = owned_run
runpy.run_path(str(ROOT/"model_window_dense.py"),run_name="__main__")
