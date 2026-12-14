"""Pinned A24 lifecycle plus same-input final gate SGEMM/final norm diagnostics."""
import hashlib
from pathlib import Path

path=Path(__file__).resolve().parent/"layer_observer_v3_window16.py"
if hashlib.sha256(path.read_bytes()).hexdigest()!="044e9a8e74ef85f95cb082c2e2ea4d46c43245aca80bc1880fddd111b1ea65f0":
    raise RuntimeError("Audited layer lifecycle changed")
source=path.read_text()
old='str(ROOT / "layer-observer-v3-hook")'
if source.count(old)!=1:
    raise RuntimeError("Final-tail path derivation mismatch")
source=source.replace(old,'str(ROOT / "tail-observer-hook") + ":" + str(ROOT / "layer-observer-v3-hook")')
source=source.replace('observer_smoke_layer_scoped16.py','observer_smoke_tail16.py')
source=source.replace('"layer_observer_v3_window16.py", "observer_smoke_layer_large16.py",',
    '"tail_observer_window16.py", "tail-observer-hook/sitecustomize.py", "tail-observer-hook/tail_observer.py", "observer_smoke_layer_scoped16.py", "layer_observer_v3_window16.py", "observer_smoke_layer_large16.py",')
exec(compile(source,str(path),"exec"),dict(__file__=str(path),__name__="__main__"))
