"""Preserve A22; require eager-sized smoke and explicit layer visits in A23."""
import hashlib
from pathlib import Path

path=Path(__file__).resolve().parent/"layer_observer_window16.py"
if hashlib.sha256(path.read_bytes()).hexdigest()!="3f9a9e26315c8e9fa09fa8f65823408baf11c574f366f6c44daae8e2055a93a9":
    raise RuntimeError("Completed layer controller changed")
source=path.read_text()
if source.count('str(ROOT / "layer-observer-hook")')!=1:
    raise RuntimeError("Layer observer path mismatch")
source=source.replace('str(ROOT / "layer-observer-hook")','str(ROOT / "layer-observer-v2-hook")')
source=source.replace('observer_smoke_layer16.py','observer_smoke_layer_large16.py')
source=source.replace('"layer_observer_window16.py", "observed_layer_request16.py",',
    '"layer_observer_v2_window16.py", "layer-observer-v2-hook/sitecustomize.py", "layer-observer-v2-hook/layer_observer_v2.py", "layer_observer_window16.py", "observed_layer_request16.py",')
exec(compile(source,str(path),"exec"),dict(__file__=str(path),__name__="__main__"))
