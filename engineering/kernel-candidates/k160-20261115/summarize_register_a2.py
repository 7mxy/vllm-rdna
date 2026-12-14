"""Evidence-only comparison; explicitly does not qualify or promote the candidate."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
baseline_path = ROOT / "j35-matched-cold3.json"
candidate_path = ROOT / "register-a2/matched-decode.json"
baseline = json.loads(baseline_path.read_text())
candidate = json.loads(candidate_path.read_text())
rows = []


def counter(metrics, name):
    return sum(value for key, value in metrics.items() if key.startswith("vllm:" + name + "{"))


for old, new in zip(baseline["runs"], candidate["runs"]):
    assert old["concurrency"] == new["concurrency"]
    requests = []
    for reference, current in zip(old["requests"], new["requests"]):
        assert reference["prompt"] == current["prompt"]
        a, b = reference["token_ids"], current["token_ids"]
        differences = [index for index, pair in enumerate(zip(a, b)) if pair[0] != pair[1]]
        requests.append(dict(
            prompt=reference["prompt"], token_ids_equal=a == b,
            first_different_token=next(iter(differences), min(len(a), len(b)) if len(a) != len(b) else None),
            baseline_output_tokens=len(a), candidate_output_tokens=len(b),
            content_equal=reference["content"] == current["content"],
            reasoning_equal=reference["reasoning"] == current["reasoning"],
            baseline_ttft_s=reference["ttft_s"], candidate_ttft_s=current["ttft_s"],
            baseline_decode_tok_s=reference["decode_tok_s"], candidate_decode_tok_s=current["decode_tok_s"],
        ))
    metrics = {}
    for name in ("aggregate_wall_tok_s", "mean_request_decode_tok_s"):
        metrics[name] = dict(baseline=old[name], candidate=new[name],
                             delta_pct=100 * (new[name]/old[name]-1))
    if old["steady_overlap"]:
        a, b = old["steady_overlap"]["aggregate_tok_s"], new["steady_overlap"]["aggregate_tok_s"]
        metrics["steady_aggregate_tok_s"] = dict(baseline=a, candidate=b, delta_pct=100*(b/a-1))
    acceptance = {}
    for label, run in (("baseline", old), ("candidate", new)):
        metrics_delta = run["acceptance_delta"]
        drafts = counter(metrics_delta, "spec_decode_num_drafts_total")
        proposed = counter(metrics_delta, "spec_decode_num_draft_tokens_total")
        accepted = counter(metrics_delta, "spec_decode_num_accepted_tokens_total")
        positions = {key: value/drafts for key, value in metrics_delta.items()
                     if key.startswith("vllm:spec_decode_num_accepted_tokens_per_pos_total{")}
        acceptance[label] = dict(drafts=drafts, proposed_tokens=proposed, accepted_tokens=accepted,
                                 fraction=accepted/proposed, accepted_probability_by_position=positions)
    rows.append(dict(concurrency=old["concurrency"], metrics=metrics, acceptance=acceptance,
                     all_request_token_ids_equal=all(row["token_ids_equal"] for row in requests),
                     uncontaminated_request_counts=bool(old.get("uncontaminated_request_accounting")
                                                       and new.get("uncontaminated_request_accounting")),
                     requests=requests))

report = dict(
    baseline=str(baseline_path), candidate=str(candidate_path),
    protocols_equal=baseline["protocol"] == candidate["protocol"], comparisons=rows,
    qualification="PROVISIONAL: one matched full-model timing pair; long-context qualification interrupted by experiment RLIMIT_FSIZE, not a demonstrated numerical kernel failure.",
    production_changed=False,
    limitations=["No repeated timing confidence interval yet.",
                 "c4 end-to-end histories may vary with scheduling; report actual equality, not assumed determinism.",
                 "The unchanged sparse-indexer all-to-all failed to allocate its384MiB shared segment under the unit's256MiB file limit; corrected retry required."]
)
output = ROOT / "REGISTER-A2-MATCHED-AB.json"
with output.open("x") as stream:
    json.dump(report, stream, indent=2)
for row in rows:
    print(json.dumps({key: row[key] for key in (
        "concurrency", "metrics", "all_request_token_ids_equal", "uncontaminated_request_counts"
    )}), flush=True)
