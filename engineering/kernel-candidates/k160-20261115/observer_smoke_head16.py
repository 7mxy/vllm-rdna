"""Require both active normalization records and production-preserving head traces."""
from pathlib import Path
import runpy
import sys

ROOT=Path(__file__).resolve().parent
runpy.run_path(str(ROOT/"observer_smoke16.py"),run_name="__main__")
out=Path(sys.argv[2])
paths=list(out.glob("head-observer-*.jsonl"))
if not paths or not any(path.stat().st_size for path in paths):
    raise RuntimeError("No live head boundary records; refusing long probes")
print("HEAD_OBSERVER_LIVE_SMOKE passed",flush=True)
