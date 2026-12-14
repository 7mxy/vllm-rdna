"""Pinned isolated lifecycle for exact tail-row coverage; never run in parallel."""
import hashlib
from pathlib import Path

path=Path(__file__).resolve().parent/"hc_sgemm_window16.py"
if hashlib.sha256(path.read_bytes()).hexdigest()!="9a1577900acb85d92b52c80d6875f0f32a2976916a00db1cd00e276a59a388f5":
    raise RuntimeError("Validated isolated lifecycle changed")
source=path.read_text()
changes=[
    ('isolated_hc_sgemm16.py','validate_dense_tail32.py'),
    ('gpu_seconds=300','gpu_seconds=600'),
    ('"--kill-after=10","300"','"--kill-after=10","600"'),
    ('timeout=330','timeout=630'),
    ('"HIP_VISIBLE_DEVICES=0",','"HIP_VISIBLE_DEVICES=0","PYTHONPATH=/opt/deepseek-v41/model-storage/dsv4-j35-runtime",'),
]
for old,new in changes:
    if source.count(old)!=1:
        raise RuntimeError("Isolated tail-row lifecycle derivation mismatch: "+old)
    source=source.replace(old,new)
source=source.replace("HC_SGEMM_ISOLATED","DENSE_TAIL_ISOLATED")
source=source.replace("GPU0 native BLAS before/deterministic/after","GPU0 exact dense2D126/510/512 rows; original pinned prefill reference")
exec(compile(source,str(path),"exec"),dict(__file__=str(path),__name__="__main__"))
