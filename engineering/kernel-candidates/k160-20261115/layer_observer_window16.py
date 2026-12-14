"""Owned baseline diagnostic for the last-prefill-token first-divergence trace."""
import hashlib
from pathlib import Path

path=Path(__file__).resolve().parent/"lp_observer_window16.py"
if hashlib.sha256(path.read_bytes()).hexdigest()!="54dcbb7daa19a18c23fd23e815ad08552a9b5ded5ea47213c37d0f0ba094f173":
    raise RuntimeError("Owned observer lifecycle reference changed")
source=path.read_text()
changes=[
    ('str(ROOT / "lp-observer-hook")','str(ROOT / "layer-observer-hook") + ":" + str(ROOT / "lp-observer-v4-hook") + ":" + str(ROOT / "lp-observer-v2-hook")'),
    ('str(ROOT/"observed_focus_request16.py")','str(ROOT/"observed_layer_request16.py")'),
    ('"lp_observer_window16.py", "observed_focus_request16.py",',
     '"layer_observer_window16.py", "observed_layer_request16.py", "observer_smoke_layer16.py", "observer_smoke_head16.py", "observer_smoke16.py", "layer-observer-hook/sitecustomize.py", "layer-observer-hook/layer_observer.py", "lp-observer-v4-hook/head_observer_v2.py", "lp-observer-v3-hook/head_observer.py", "lp-observer-v2-hook/lp_observer_v2.py", "lp_observer_window16.py", "observed_focus_request16.py",'),
]
for old,new in changes:
    if source.count(old)!=1:
        raise RuntimeError("Layer boundary diagnostic derivation mismatch")
    source=source.replace(old,new)
old="tests='''        subprocess.run("
new="tests='''        subprocess.run([VENV,\"-B\",str(ROOT/\"observer_smoke_layer16.py\"),\"http://127.0.0.1:18321\",str(OUT)],check=True,timeout=150)\n        subprocess.run("
if source.count(old)!=1:
    raise RuntimeError("Layer smoke derivation mismatch")
source=source.replace(old,new).replace('J36baseline+diagnosticobserver','J36baseline+lastprefillboundaryobserver')
exec(compile(source,str(path),"exec"),dict(__file__=str(path),__name__="__main__"))
