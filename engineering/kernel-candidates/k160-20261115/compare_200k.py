"""Exact generated-trajectory logprob evidence for identical near200K functional prompts."""
import json
from pathlib import Path
import re
import struct
import sys

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "j35-native-200k-cold5"
OTHER = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "j35-native-200k-warm5")
a_plan = json.loads((REFERENCE / "plan.json").read_text())
b_plan = json.loads((OTHER / "plan.json").read_text())
a = json.loads((REFERENCE / "result.json").read_text())
b = json.loads((OTHER / "result.json").read_text())
required = ("prompt_sha256", "prompt_ids_sha256", "system", "thinking", "max_tokens", "temperature", "seed")
same_input = all(a_plan[key] == b_plan[key] for key in required)


def fp32(value):
    return struct.pack("!f", value).hex()


def lp(record):
    return record["token"], record.get("bytes"), fp32(record["logprob"])


def top(record):
    return [lp(value) for value in record.get("top_logprobs", [])]


def metric_delta(row, name):
    pattern = r"^vllm:" + name + r"\{[^}]*\} ([0-9.e+]+)$"
    return sum(map(float, re.findall(pattern, row["metrics_after"], re.M))) - sum(
        map(float, re.findall(pattern, row["metrics_before"], re.M)))


same_lengths = len(a["logprobs"]) == len(b["logprobs"])
report = dict(
    reference=str(REFERENCE), other=str(OTHER), identical_input_and_sampling=same_input,
    both_strict_exact=a["strict_exact"] and b["strict_exact"],
    token_ids_equal=a["token_ids"] == b["token_ids"],
    logprob_positions=[len(a["logprobs"]), len(b["logprobs"])],
    generated_token_logprob_fp32_bits_equal=same_lengths and all(lp(x) == lp(y) for x, y in zip(a["logprobs"], b["logprobs"])),
    ordered_top5_fp32_bits_equal=same_lengths and all(top(x) == top(y) for x, y in zip(a["logprobs"], b["logprobs"])),
    reference_prompt_tokens=a["usage"]["prompt_tokens"], other_prompt_tokens=b["usage"]["prompt_tokens"],
    reference_cached_prompt_tokens=metric_delta(a, "prompt_tokens_cached_total"),
    other_cached_prompt_tokens=metric_delta(b, "prompt_tokens_cached_total"),
    reference_ttft_s=a["ttft_s"], other_ttft_s=b["ttft_s"],
    caveat="These are logprobs on the generated exact-key trajectory, not a full200K prompt-logprob dump. Cold/warm baseline comparison establishes this protocol's cache behaviour; candidate arithmetic claims require independent59K teacher forcing too."
)
output = ROOT / (OTHER.name + "-vs-200k-reference.json")
with output.open("x") as stream:
    json.dump(report, stream, indent=2)
print("COMPARE_200K " + json.dumps(report), flush=True)
