"""Exact trajectory and performance comparison; all short repeats retained."""
import json
from pathlib import Path
import statistics
import struct

ROOT = Path(__file__).resolve().parent
report = dict(baseline="register-a14", candidate="register-a15", long_context=[], short_decode=[], promoted=False)


def load(path):
    return json.loads(path.read_text())


def lp(record):
    return record["token"], record.get("bytes"), struct.pack("!f", record["logprob"]).hex()


def bits(record):
    return lp(record), [lp(x) for x in record.get("top_logprobs", [])]


for target in (59000,131072,200000):
    folders = [ROOT/tag/"long-decode"/str(target) for tag in ("register-a14","register-a15")]
    plans = [load(folder/"plan.json") for folder in folders]
    rows = [load(folder/"result.json") for folder in folders]
    same_plans = plans[0] == plans[1]
    ids_equal = rows[0]["token_ids"] == rows[1]["token_ids"]
    lp_equal = len(rows[0]["logprobs"]) == len(rows[1]["logprobs"]) == 512 and all(
        bits(a) == bits(b) for a,b in zip(rows[0]["logprobs"], rows[1]["logprobs"]))
    report["long_context"].append(dict(target_tokens=target, identical_plan=same_plans,
        actual_input_tokens=[x["usage"]["prompt_tokens"] for x in rows],
        actual_output_tokens=[x["usage"]["completion_tokens"] for x in rows],
        generated_ids_equal=ids_equal, generated_lp_and_ordered_top5_fp32_bits_equal=lp_equal,
        ttft_s=[x["ttft_s"] for x in rows], ttft_reduction_fraction=1-rows[1]["ttft_s"]/rows[0]["ttft_s"],
        decode_tok_s=[x["decode_tok_s"] for x in rows], decode_ratio=rows[1]["decode_tok_s"]/rows[0]["decode_tok_s"]))
for concurrency in (1,3,4):
    arms = []
    for tag in ("register-a14","register-a15"):
        values = []
        for repeat in range(3):
            run = next(x for x in load(ROOT/tag/("matched-r"+str(repeat)+".json"))["runs"] if x["concurrency"] == concurrency)
            values.append(dict(repeat=repeat, mean_request=run["mean_request_decode_tok_s"],
                               wall=run["aggregate_wall_tok_s"], steady=run["steady_overlap"], acceptance=run["acceptance_delta"]))
        arms.append(dict(tag=tag, all_repeats=values, mean_wall=statistics.mean(x["wall"] for x in values),
                         median_wall=statistics.median(x["wall"] for x in values)))
    report["short_decode"].append(dict(concurrency=concurrency, arms=arms,
        caveat="Keep every run, including baseline stalls. C4 scheduling and trajectories vary; do not present this as fixed-history arithmetic equivalence."))
active = [load(p) for p in (ROOT/"register-a15").glob("dense-2d-*.json")]
active = [x for x in active if x["selected"] and x["checked"]]
report["candidate_actual_worker_proofs_pass"] = len(active) == 4 and all(not x["mismatches"] and
    x["sha256"] == "0037d6c2c88b8f17ad75de79dcf66c04c8b6d74276f0300d7ba4d6992352a418" for x in active)
report["candidate_actual_worker_proofs"] = active
report["interpretation"] = "Long-decode throughput is approximately flat; dense2D targets prefill. Long output exactness is assessed independently from timing, with prior TF85 evidence retained. Prefix-off and allocator/profiling qualifications remain."
with (ROOT/"LONG-DECODE-A14-A15-COMPARISON.json").open("x") as stream:
    json.dump(report,stream,indent=2)
print(json.dumps(dict(long_context=report["long_context"], actual_worker_proofs_pass=report["candidate_actual_worker_proofs_pass"])))
