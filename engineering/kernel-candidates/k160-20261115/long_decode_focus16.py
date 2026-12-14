"""Pinned131K-only derivation; leave the validated three-length probe untouched."""
import hashlib
from pathlib import Path

source_path = Path(__file__).resolve().parent/"long_decode16.py"
if hashlib.sha256(source_path.read_bytes()).hexdigest() != "dbfa595c1acf2b9f5713acbefdb77f1848d88d41ffa6efa273a5478b9690ce5f":
    raise RuntimeError("Long-decode fixture changed")
source = source_path.read_text()
old = "for target in (59000, 131072, 200000):"
if source.count(old) != 1:
    raise RuntimeError("Focused fixture derivation mismatch")
source = source.replace(old,"for target in (131072,):")
exec(compile(source,str(source_path),"exec"),dict(__file__=str(source_path),__name__="__main__"))
