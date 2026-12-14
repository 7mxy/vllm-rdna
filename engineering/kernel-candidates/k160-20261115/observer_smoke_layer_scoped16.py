"""Require eager stage coverage and per-worker model-boundary cleanup installation."""
from pathlib import Path
import runpy
import sys

ROOT=Path(__file__).resolve().parent
runpy.run_path(str(ROOT/"observer_smoke_layer_large16.py"),run_name="__main__")
out=Path(sys.argv[2])
paths=list(out.glob("layer-observer-*.jsonl"))
if not paths:
    raise RuntimeError("No live layer records")
for path in paths:
    pid=path.stem.rsplit("-",1)[-1]
    if not (out/("layer-model-boundary-install-"+pid+".json")).exists():
        raise RuntimeError("Missing target/draft boundary installation for "+pid)
    if not (out/("layer-model-return-"+pid+".jsonl")).exists():
        raise RuntimeError("No completed target-model scope for "+pid)
print("LAYER_TARGET_SCOPE_SMOKE passed",flush=True)
