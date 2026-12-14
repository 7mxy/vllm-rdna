"""Require active head, logprob and layer-stage records before long prefill."""
from pathlib import Path
import runpy
import sys

ROOT=Path(__file__).resolve().parent
runpy.run_path(str(ROOT/"observer_smoke_head16.py"),run_name="__main__")
out=Path(sys.argv[2])
records=list(out.glob("layer-observer-*.jsonl"))
if not records or not any(path.stat().st_size for path in records):
    raise RuntimeError("No live layer-stage records; refusing long probes")
print("LAYER_OBSERVER_LIVE_SMOKE passed",flush=True)
