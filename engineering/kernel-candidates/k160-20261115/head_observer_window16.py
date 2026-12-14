"""Pinned active-runner diagnostic extended with LM-head boundary observations."""
import hashlib
from pathlib import Path

path=Path(__file__).resolve().parent/"lp_observer_v2_window16.py"
if hashlib.sha256(path.read_bytes()).hexdigest()!="b6f56cf9f3f4ceac40679908aa48e0768dc80f22c1bd3afaaad36767bcb4579f":
    raise RuntimeError("Completed observer controller changed")
source=path.read_text()
old='str(ROOT / "lp-observer-v2-hook")'
if source.count(old)!=1:
    raise RuntimeError("Head observer path derivation mismatch")
source=source.replace(old,'str(ROOT / "lp-observer-v3-hook") + ":" + str(ROOT / "lp-observer-v2-hook")')
source=source.replace('"lp_observer_v2_window16.py", "observer_smoke16.py",',
    '"head_observer_window16.py", "lp-observer-v3-hook/sitecustomize.py", "lp-observer-v3-hook/head_observer.py", "lp_observer_v2_window16.py", "observer_smoke16.py",')
old='str(ROOT/\\"observer_smoke16.py\\")'
if source.count(old)!=1:
    raise RuntimeError("Mandatory head smoke derivation mismatch")
source=source.replace(old,'str(ROOT/\\"observer_smoke_head16.py\\")')
source=source.replace('"head_observer_window16.py", "lp-observer-v3-hook/sitecustomize.py",',
    '"head_observer_window16.py", "observer_smoke_head16.py", "lp-observer-v3-hook/sitecustomize.py",')
exec(compile(source,str(path),"exec"),dict(__file__=str(path),__name__="__main__"))
