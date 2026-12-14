"""Declared8K different-content warmup; never counted as a timed canonical probe."""
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
base=ROOT/"prefill_baseline.py"
source=base.read_text()
replacements={"for size in (8192, 32768, 59000, 131072, 200000):":"for size in (8192,):",
              "random.Random(20261115 + size)":"random.Random(20261115 + size + 1000003)"}
for old,new in replacements.items():
    if source.count(old)!=1: raise RuntimeError("Warmup protocol mismatch")
    source=source.replace(old,new)
with (ROOT/(sys.argv[3]+"-warmup-protocol.json")).open("x") as stream:
    json.dump(dict(base_sha256=hashlib.sha256(base.read_bytes()).hexdigest(),seed_offset=1000003,
        warmup_tokens=8192,scope="Different content, same shapes; canonical timed requests remain unchanged and must have zero cache hits."),stream,indent=2)
exec(compile(source,str(ROOT/"warmup.generated.py"),"exec"),dict(__file__=str(base),__name__="__main__"))
