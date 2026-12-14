"""Corrected head observer, preserving the smoke-failed A20 derivation."""
import hashlib
from pathlib import Path

path=Path(__file__).resolve().parent/"head_observer_window16.py"
if hashlib.sha256(path.read_bytes()).hexdigest()!="5720b3ea82f9d807009b40d7fe92fc06e1616c0a3f8c6bce36747cbad3b3b59e":
    raise RuntimeError("Completed head controller reference changed")
source=path.read_text()
old='str(ROOT / "lp-observer-v3-hook")'
if source.count(old)!=1:
    raise RuntimeError("Corrected head observer path mismatch")
source=source.replace(old,'str(ROOT / "lp-observer-v4-hook")')
source=source.replace('"head_observer_window16.py", "lp-observer-v3-hook/sitecustomize.py",',
    '"head_observer_v2_window16.py", "lp-observer-v4-hook/sitecustomize.py", "lp-observer-v4-hook/head_observer_v2.py", "head_observer_window16.py", "lp-observer-v3-hook/sitecustomize.py",')
exec(compile(source,str(path),"exec"),dict(__file__=str(path),__name__="__main__"))
