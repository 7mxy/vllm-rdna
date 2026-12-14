"""Evidence-only dispatch/performance analysis; no live policy or source changes."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
micro = json.loads((ROOT / "register-isolated.json").read_text())
table = []
for row in micro["timings"]:
    table.append(dict(m=row["m"], n=row["n"], old_us=row["reference"]["median_us"],
        new_us=row["candidate"]["median_us"], speedup=row["speedup"],
        production_eligible=not (row["m"] > 12 and row["n"] == 2048)))
reference = json.loads((ROOT / "j35-matched-cold3.json").read_text())
current = json.loads((ROOT / "register-a5/matched-decode.json").read_text())
comparisons = []
for a, b in zip(reference["runs"], current["runs"]):
    comparisons.append(dict(concurrency=a["concurrency"],
        ids_equal=[x["token_ids"] == y["token_ids"] for x, y in zip(a["requests"], b["requests"])],
        reference_acceptance=a["acceptance_delta"], candidate_acceptance=b["acceptance_delta"],
        reference_decode_rates=a["per_request_decode_tok_s"], candidate_decode_rates=b["per_request_decode_tok_s"]))
report = dict(micro_table=table, current_matched_comparisons=comparisons,
    slower_eligible_micro_shapes=[row for row in table if row["production_eligible"] and row["speedup"] < 1],
    caveat="Micro reference at M16,N2048 is sealed custom kernel, not production's BLAS fallback; it is excluded. "
           "Matched API rate differences with changing accepted drafts/histories are not isolated kernel causality.")
with (ROOT / "SMALL-DISPATCH-AND-A5-ACCEPTANCE.json").open("x") as stream:
    json.dump(report, stream, indent=2)
for row in table:
    print(json.dumps(row), flush=True)
for row in comparisons:
    print("CURRENT_ACCEPTANCE " + json.dumps(row), flush=True)
