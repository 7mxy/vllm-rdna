"""CPU-only post-window aggregation; never invent/extrapolate missing timings."""
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0,str(Path(__file__).parent / "runtime-site"))
from j46_diagnostics.core import union_ms

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "attempt"


def main():
    if not (OUT / "requests.json").exists() or not (OUT / "recovery.json").exists():
        raise RuntimeError("No complete measurement and verified J40 restoration; do not aggregate as success")
    requests = json.loads((OUT / "requests.json").read_text())
    timing, counters = {}, []
    for tag in ("prefill32k","prefill131k"):
        directory=Path(requests[tag]["cells"]["profile"])
        activation=json.loads((directory / "worker-activation.json").read_text())
        pids=set(activation["identities"])
        records=[json.loads(p.read_text()) for p in (directory / "evidence").glob("prefill*-step*-pid*.json") if "-csr" not in p.name]
        subset = [row for row in records if row["case"] == tag]
        if not requests[tag].get("numerical",{}).get("strict_exact"):
            raise RuntimeError("Numerical gate did not pass")
        for mode in ("reference","instrumented"):
            if not requests[tag][mode]["cache_proof"]["cold_prefix_verified"]:
                raise RuntimeError("Cold-prefix proof missing")
        if len(subset) != 8 or {str(row["pid"]) for row in subset} != pids:
            raise RuntimeError("Missing two full-step observations on each of four current workers")
        if any(sum(str(row["pid"]) == pid for row in subset) != 2 for pid in pids):
            raise RuntimeError("Unbalanced worker observations")
        for row in subset:
            if {item["layer"] for item in row["coverage"]} != {2,3,42}:
                raise RuntimeError("Missing complete-prefix coverage on selected layers")
            if row["attention_share"] is None:
                raise RuntimeError("Attention critical-path attribution UNRESOLVED")
            minimum = 16000 if tag == "prefill32k" else 100000
            if any(cov.get("max_full_sequence_length") is None or cov["max_full_sequence_length"] < minimum for cov in row["coverage"]):
                raise RuntimeError("Step counter did not select intended late context; no inferred context length")
        perturbation = requests[tag]["observer_wall_ratio"]
        stages = {}
        for name in {stage["name"] for row in subset for stage in row["stages"] if not stage["name"].startswith("attention.forward:")}:
            values = [union_ms([(s["start_ms"],s["end_ms"]) for s in row["stages"] if s["name"] == name]) for row in subset]
            stages[name] = dict(instrumented_union_ms_per_step_median=statistics.median(values),
                                additive_to_other_stages=False)
        ceilings = []
        for row in subset:
            gather = [s for s in row["stages"] if s["name"] == "gather_dequant_materialize"]
            if len(gather) < 43:
                raise RuntimeError("Missing gather boundaries; do not assume unobserved cost is zero")
            fraction = union_ms([(s["start_ms"],s["end_ms"]) for s in gather]) / row["step_gpu_ms_instrumented"]
            ceilings.append(100*fraction/(1-fraction) if 0 <= fraction < 1 else None)
        timing[tag] = dict(stage_intervals=stages,
            attention_share_instrumented_median=statistics.median(row["attention_share"] for row in subset),
            measured_reference_prefill=requests[tag]["reference"], measured_instrumented_prefill=requests[tag]["instrumented"],
            observer_wall_ratio=perturbation, material_perturbation=abs(perturbation-1)>0.05,
            j40_unperturbed_share_status="UNRESOLVED if observer changes runtime materially; never subtract nested spans",
            remove_all_gather_ceiling_pct_by_sample=ceilings,
            ceiling_note="Generous same-step upper bound under instrumentation, not a predicted gain or traffic-proportional selective-gather saving",
            actual_DRAM_bytes=None, numerical=requests[tag]["numerical"])
        for row in subset:
            for cov in row["coverage"]:
                counters.append(dict(case=tag, pid=row["pid"], step=row["step"], **cov))
    (ROOT / "attention-stage-timing.json").write_text(json.dumps(dict(status="MEASURED_UNDER_INSTRUMENTATION",cases=timing),indent=2))
    (ROOT / "csr-coverage.json").write_text(json.dumps(dict(status="MEASURED_COMPLETE_PREFIX",sampled_layers=[2,3,42],
        all_layers_coverage_measured=False, records=counters,
        traffic_caveat="Logical row coverage and source-requested bytes are not measured memory traffic"),indent=2))


if __name__ == "__main__":
    main()
