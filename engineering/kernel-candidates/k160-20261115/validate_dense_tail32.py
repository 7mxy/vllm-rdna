"""Pinned exact dense2D validation/timings for126/510/512 rows only.

The real prefill profile observed510 rows and J34 chunks at128, leaving a126
tail. Do not infer a full-model gain from these isolated timing measurements.
"""
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
path=ROOT/"validate_dense_2d.py"
expected="1cd3925046794992b227a59ffa4876b1869b6adbc4e00b5df9f17c9769490385"
if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
    raise RuntimeError("Validated dense2D test source changed")
if hashlib.sha256((ROOT/"build-dense-2d-a1/kp_dense_2d_a1.so").read_bytes()).hexdigest()!="0037d6c2c88b8f17ad75de79dcf66c04c8b6d74276f0300d7ba4d6992352a418":
    raise RuntimeError("Candidate dense2D library seal mismatch")
if hashlib.sha256(Path("/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-perf-20261023/libdense_mtile_m32.so").read_bytes()).hexdigest()!="22384f9ad64ea4dfde045369faf91db69354e39c5ae255963bd7914576defe0a":
    raise RuntimeError("Actual production reference library seal mismatch")
source=path.read_text()
changes=[
    ('OUT=ROOT/"dense-2d-isolated-a1"','OUT=ROOT/"dense-2d-tail-isolated-a32"'),
    ('for m in (3,32,64,126,128,256,510):','for m in (126,510,512):'),
    ('if pattern==0 and m in (32,64,128):','if pattern==0:'),
    ('torch.ops.load_library(str(ROOT/"build-dense-2d-a1/kp_dense_2d_a1.so"))',
     '''if hashlib.sha256((ROOT/"build-dense-2d-a1/kp_dense_2d_a1.so").read_bytes()).hexdigest()!="0037d6c2c88b8f17ad75de79dcf66c04c8b6d74276f0300d7ba4d6992352a418":
    raise RuntimeError("Candidate dense2D library seal mismatch")
torch.ops.load_library(str(ROOT/"build-dense-2d-a1/kp_dense_2d_a1.so"))'''),
]
for old,new in changes:
    if source.count(old)!=1:
        raise RuntimeError("Tail-only dense validator derivation mismatch")
    source=source.replace(old,new)
compile(source,str(path),"exec")
if "--prepare-only" in sys.argv:
    report=dict(original_validator_sha256=expected,derived_sha256=hashlib.sha256(source.encode()).hexdigest(),
        rows=[126,510,512],expected_numerical_cases=180,expected_timing_cases=90,
        reference_sha256="22384f9ad64ea4dfde045369faf91db69354e39c5ae255963bd7914576defe0a",
        candidate_sha256="0037d6c2c88b8f17ad75de79dcf66c04c8b6d74276f0300d7ba4d6992352a418",
        no_policy_change=True,no_gpu_initialisation=True)
    with (ROOT/"DENSE-TAIL-CPU-PREPARE-20261116.json").open("x") as stream:
        json.dump(report,stream,indent=2)
    print(json.dumps(report))
    raise SystemExit(0)
exec(compile(source,str(path),"exec"),dict(__file__=str(path),__name__="__main__"))
