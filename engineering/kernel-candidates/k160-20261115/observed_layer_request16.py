"""Pinned131K fixture with8 output tokens for a prefill-boundary diagnostic."""
import hashlib
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
path=ROOT/"long_decode16.py"
if hashlib.sha256(path.read_bytes()).hexdigest()!="dbfa595c1acf2b9f5713acbefdb77f1848d88d41ffa6efa273a5478b9690ce5f":
    raise RuntimeError("Pinned diagnostic fixture changed")
source=path.read_text()
if source.count("for target in (59000, 131072, 200000):")!=1 or source.count("max_tokens=512")!=2:
    raise RuntimeError("Last-prefill diagnostic fixture mismatch")
source=source.replace("for target in (59000, 131072, 200000):","for target in (131072,):").replace("max_tokens=512","max_tokens=8")
control=Path(sys.argv[2]).parent/"logprob-observer-control.txt"
label=Path(sys.argv[2]).name
with control.open("x") as stream:
    stream.write(label)
try:
    exec(compile(source,str(path),"exec"),dict(__file__=str(path),__name__="__main__"))
finally:
    if control.exists() and control.read_text()==label:
        control.unlink()
