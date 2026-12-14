"""Preserve A23; add explicit target-versus-draft diagnostic state ownership."""
import hashlib
from pathlib import Path

path=Path(__file__).resolve().parent/"layer_observer_v2_window16.py"
if hashlib.sha256(path.read_bytes()).hexdigest()!="43823aa7c590a3b4df3ac8b075f30829baff33b2645f1dc257c9fcc0a8f23e43":
    raise RuntimeError("Completed trace controller changed")
source=path.read_text()
old='str(ROOT / "layer-observer-v2-hook")'
if source.count(old)!=1:
    raise RuntimeError("Scoped layer trace path mismatch")
source=source.replace(old,'str(ROOT / "layer-observer-v3-hook")')
source=source.replace('observer_smoke_layer_large16.py','observer_smoke_layer_scoped16.py')
source=source.replace('"layer_observer_v2_window16.py", "layer-observer-v2-hook/sitecustomize.py",',
    '"layer_observer_v3_window16.py", "observer_smoke_layer_large16.py", "layer-observer-v3-hook/sitecustomize.py", "layer-observer-v3-hook/layer_observer_v3.py", "layer_observer_v2_window16.py", "layer-observer-v2-hook/sitecustomize.py",')
exec(compile(source,str(path),"exec"),dict(__file__=str(path),__name__="__main__"))
