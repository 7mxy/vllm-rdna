"""Reuse frozen59K teacher forcing and enforce exact FP32-bit agreement."""
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
BASE, TAG = sys.argv[1:3]
OUT = ROOT / TAG
OUT.mkdir(exist_ok=False)
client = Path("/opt/deepseek-v41/splitk/stagej17_tf_client.py")
(OUT / "provenance.json").write_text(json.dumps(dict(base=BASE, client=str(client),
    client_sha256=hashlib.sha256(client.read_bytes()).hexdigest(), reference="baseline-cold2/j17-tf.json"), indent=2))
env = dict(os.environ, ARM_OUT=str(OUT), FAST_BASE=BASE, PYTHONDONTWRITEBYTECODE="1",
           HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="")
subprocess.run([sys.executable, "-B", str(client)], env=env, check=True, timeout=1600)
current = json.loads((OUT / "j17-tf.json").read_text())["results"]
reference = json.loads((ROOT / "baseline-cold2/j17-tf.json").read_text())["results"]


def bits(value):
    return struct.pack("!f", value).hex()


comparisons = {}
for key, result in current.items():
    a, b = result["positions"], reference[key]["positions"]
    comparisons[key] = dict(positions=len(a),
        ref_bits_equal=len(a) == len(b) and all(x["ref_token"] == y["ref_token"] and
            bits(x["ref_logprob"]) == bits(y["ref_logprob"]) for x, y in zip(a, b)),
        topk_bits_equal=len(a) == len(b) and all(
            [(t, bits(lp)) for t, lp in x["top"]] == [(t, bits(lp)) for t, lp in y["top"]]
            for x, y in zip(a, b)))
passed = set(comparisons) == set(reference) and all(
    row["ref_bits_equal"] and row["topk_bits_equal"] for row in comparisons.values())
report = dict(all_exact=passed, comparisons=comparisons)
(OUT / "comparison.json").write_text(json.dumps(report, indent=2))
print("TEACHER_GATE " + json.dumps(report), flush=True)
if not passed:
    raise RuntimeError("Teacher-forced bitwise gate failed; retain and diagnose")
