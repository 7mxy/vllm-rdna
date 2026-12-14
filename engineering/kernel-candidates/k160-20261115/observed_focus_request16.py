"""Enable worker observation only around one pinned focused request."""
import hashlib
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
path=ROOT/"long_decode16.py"
if hashlib.sha256(path.read_bytes()).hexdigest()!="dbfa595c1acf2b9f5713acbefdb77f1848d88d41ffa6efa273a5478b9690ce5f":
    raise RuntimeError("Pinned fixture changed")
source=path.read_text()
old="for target in (59000, 131072, 200000):"
if source.count(old)!=1:
    raise RuntimeError("Focused fixture derivation mismatch")
source=source.replace(old,"for target in (131072,):")
destination=Path(sys.argv[2])
control=destination.parent/"logprob-observer-control.txt"
label=destination.name
with control.open("x") as stream:
    stream.write(label)
try:
    exec(compile(source,str(path),"exec"),dict(__file__=str(path),__name__="__main__"))
finally:
    if control.exists() and control.read_text()==label:
        control.unlink()
