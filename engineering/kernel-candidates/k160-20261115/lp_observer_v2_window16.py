"""Corrected active-runner observer, with mandatory live smoke before long tests."""
import hashlib
from pathlib import Path

path=Path(__file__).resolve().parent/"lp_observer_window16.py"
if hashlib.sha256(path.read_bytes()).hexdigest()!="54dcbb7daa19a18c23fd23e815ad08552a9b5ded5ea47213c37d0f0ba094f173":
    raise RuntimeError("Observer controller reference changed")
source=path.read_text()
source=source.replace('str(ROOT / "lp-observer-hook")','str(ROOT / "lp-observer-v2-hook")')
source=source.replace('"lp_observer_window16.py", "observed_focus_request16.py",',
    '"lp_observer_v2_window16.py", "observer_smoke16.py", "lp-observer-v2-hook/sitecustomize.py", "lp-observer-v2-hook/lp_observer_v2.py", "lp_observer_window16.py", "observed_focus_request16.py",')
old="tests='''        subprocess.run("
new="tests='''        subprocess.run([VENV,\"-B\",str(ROOT/\"observer_smoke16.py\"),\"http://127.0.0.1:18321\",str(OUT)],check=True,timeout=150)\n        subprocess.run("
if source.count(old)!=1:
    raise RuntimeError("Observer smoke derivation mismatch")
source=source.replace(old,new)
source=source.replace('J36baseline+diagnosticobserver','J36baseline+activeGPUrunnerdiagnosticobserver')
exec(compile(source,str(path),"exec"),dict(__file__=str(path),__name__="__main__"))
