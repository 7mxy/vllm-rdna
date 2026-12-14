"""Summarize existing measurements only. Do not profile or submit model requests."""
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parent
KP = ROOT.parent
samples = []
for path in sorted((KP / "register-a29").glob("kp-profile-pid*.json")):
    raw = json.loads(path.read_text())
    for label, values in raw["labels"].items():
        step = values.get("step", {})
        if not step.get("steps") or label.startswith("smoke"):
            continue
        gpu = step["gpu_ms"] / step["steps"]
        named = {}
        for name, row in values.items():
            if name == "step" or name.startswith(("seg", "replay.")):
                continue
            per_step = row["gpu_ms"] / row["steps"]
            named[name] = dict(gpu_ms_per_step=per_step, calls=row["calls"],
                               inclusive_percent_of_same_step=100 * per_step / gpu)
        replay = {name: row for name, row in values.items() if name.startswith("replay.")}
        samples.append(dict(worker=path.stem, label=label, step_gpu_ms=gpu,
            step_host_ms=step["host_ms"] / step["steps"], named_spans=named,
            replay=replay, no_named_component_attribution=not bool(named)))
labels = {}
for label in sorted({row["label"] for row in samples}):
    rows = [row for row in samples if row["label"] == label]
    labels[label] = dict(worker_rank_samples=len(rows),
        step_gpu_ms_range=[min(row["step_gpu_ms"] for row in rows), max(row["step_gpu_ms"] for row in rows)],
        step_host_ms_range=[min(row["step_host_ms"] for row in rows), max(row["step_host_ms"] for row in rows)],
        named_spans={name: dict(
            gpu_ms_per_step_median=statistics.median(row["named_spans"][name]["gpu_ms_per_step"] for row in rows if name in row["named_spans"]),
            inclusive_same_step_percent_median=statistics.median(row["named_spans"][name]["inclusive_percent_of_same_step"] for row in rows if name in row["named_spans"]))
            for name in sorted({name for row in rows for name in row["named_spans"]})})
performance = {}
for path in sorted((KP / "register-a40/candidate-prefill").glob("*.json")):
    row = json.loads(path.read_text())
    if "prompt_tokens" in row:
        performance[str(row["prompt_tokens"])] = dict(j40_tok_s=row["prefill_tok_s"], source=str(path),
            component_breakdown="NOT MEASURED", protocol="A40 candidate; do not claim matched A41 control")
a41 = json.loads((KP / "register-a41/audit.json").read_text())["gates"]["G5_performance"]
performance["matched_131k_200k"] = a41
report = dict(j40_prefill=performance,
    j40_decode=dict(c1=30.83, c3=61.12, c4=73.29, component_breakdown="NOT MEASURED on J40"),
    historical_profile_release="J36 diagnostic A29, not J40",
    historical_profile_coverage="131K prefill sampled component steps; c1/c3 replay groups, no c4 sample",
    interpretation="Inclusive spans on different steps/ranks are not additive. GPU intervals can include host launch gaps; host/GPU intervals can overlap. Rank samples are not independent workload repeats. Missing named spans inside graphs do not show zero cost. Do not transfer these fractions to J40 or invent 8K/32K/200K breakdowns.",
    labels=labels, samples=samples,
    source="register-a29/kp-profile-pid*.json; register-a29/profile-data/lifecycle.json")
saved_fraction = 1 - 1 / 1.03
report["amdahl_conditional_only"] = []
for label, group in labels.items():
    for name, span in group["named_spans"].items():
        fraction = span["inclusive_same_step_percent_median"] / 100
        report["amdahl_conditional_only"].append(dict(label=label, component=name,
            historical_inclusive_fraction=fraction,
            local_speedup_required_for_3pct_overall=(1 / (1 - saved_fraction / fraction)
                                                    if fraction > saved_fraction else None),
            valid_current_j40_prediction=False,
            caveat="Illustration only: requires exclusive critical-path fraction equal to this historical inclusive span, which is not established."))
(ROOT / "timing-evidence.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report["amdahl_conditional_only"] if "--compact" in sys.argv
                 else dict(performance=performance, historical_diagnostic_labels=labels), indent=2))
