"""Require real HC-head SGEMM and final RMSNorm coverage before long probes."""
import json
from pathlib import Path
import runpy
import sys

ROOT=Path(__file__).resolve().parent
runpy.run_path(str(ROOT/"observer_smoke_layer_scoped16.py"),run_name="__main__")
out=Path(sys.argv[2])
for path in out.glob("layer-observer-*.jsonl"):
    pid=path.stem.rsplit("-",1)[-1]
    for prefix in ("hc-tail-","hc-tail-norm-"):
        proof=out/(prefix+pid+".jsonl")
        if not proof.exists() or not proof.stat().st_size:
            raise RuntimeError("No live final-tail coverage: "+str(proof))
        if not any(json.loads(line)["label"]=="smoke" for line in proof.read_text().splitlines()):
            raise RuntimeError("Final-tail smoke label missing")
print("HC_TAIL_AND_NORM_LIVE_SMOKE passed",flush=True)
