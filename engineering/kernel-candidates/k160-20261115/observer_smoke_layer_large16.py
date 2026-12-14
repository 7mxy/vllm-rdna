"""Use an eager-sized prefill rather than a <=16-token captured graph smoke."""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
source=(ROOT/"observer_smoke16.py").read_text()
old='content="Reply exactly READY."'
new='content="Reply exactly READY.\\nDiagnostic padding: "+"storage "*256'
if source.count(old)!=1:
    raise RuntimeError("Large eager smoke derivation mismatch")
source=source.replace(old,new)
exec(compile(source,str(ROOT/"observer_smoke16.py"),"exec"),dict(__file__=str(ROOT/"observer_smoke16.py"),__name__="__main__"))
out=Path(sys.argv[2])
for prefix in ("head-observer-","layer-observer-"):
    paths=list(out.glob(prefix+"*.jsonl"))
    if not paths or not any(path.stat().st_size for path in paths):
        raise RuntimeError("No live eager coverage for "+prefix+"; refusing long probes")
print("HEAD_AND_LAYER_EAGER_SMOKE passed",flush=True)
