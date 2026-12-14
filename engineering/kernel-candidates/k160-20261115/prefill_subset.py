"""Run the exact existing prefill protocol at only its first three lengths."""
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
base=ROOT/"prefill_baseline.py"
source=base.read_text()
old="for size in (8192, 32768, 59000, 131072, 200000):"
if source.count(old)!=1:
    raise RuntimeError("Prefill protocol changed; review before subsetting")
source=source.replace(old,"for size in (8192, 32768, 59000):")
label=sys.argv[3]
proof=ROOT/(label+"-prefill-protocol.json")
with proof.open("x") as stream:
    json.dump(dict(base=str(base),base_sha256=hashlib.sha256(base.read_bytes()).hexdigest(),
        change="Only length tuple shortened; prompts/RNG/API parameters/TTFT/accounting unchanged",
        generated_sha256=hashlib.sha256(source.encode()).hexdigest()),stream,indent=2)
exec(compile(source,str(ROOT/"prefill_subset.generated.py"),"exec"),dict(__file__=str(base),__name__="__main__"))
