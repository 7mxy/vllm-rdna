"""Audit isolated original-BLAS determinism discriminator and J36 restoration."""
import json
from pathlib import Path
import statistics
from audit_long_decode16 import verify_j36

ROOT=Path(__file__).resolve().parent
summary=json.loads((ROOT/"hc-sgemm-isolated-a26/summary.json").read_text())
phases=summary["phases"]
report=dict(production=verify_j36(),errors=summary["errors"],phases=[],production_modified=False,
    conclusion="Original native BLAS becomes repeatable with PyTorch deterministic algorithms, and returns to variation after restoring False. Model-level fix remains unqualified/unpromoted.",
    numerical_caveat="A deterministic reduction order cannot be bit-identical to every member of a nondeterministic old-output set. This does not waive exactness or approve a baseline change.")
for phase in phases:
    values=[sample["gpu_ms"] for sample in phase["samples"]]
    report["phases"].append(dict(name=phase["name"],samples=len(values),unique_outputs=phase.get("unique_outputs"),
        median_gpu_ms=statistics.median(values),min_gpu_ms=min(values),max_gpu_ms=max(values),
        maximum_difference_from_first_default=max(sample["max_abs_from_first_default"] for sample in phase["samples"])))
report["discriminator_pass"]=not summary["errors"] and [phase["unique_outputs"] for phase in phases]==[20,1,20]
report["rocblas_libraries"]=summary["rocblas_libraries"]
report["torch_version"]=summary["torch_version"]
report["hip_version"]=summary["hip_version"]
with (ROOT/"HC-SGEMM-A26-DETERMINISM-AUDIT.json").open("x") as stream:
    json.dump(report,stream,indent=2)
print(json.dumps({key:report[key] for key in ("discriminator_pass","phases","numerical_caveat")}))
raise SystemExit(0 if report["discriminator_pass"] else 1)
