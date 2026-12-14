"""Derive shared-prefix divergence evidence without modifying captured inputs."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

from tokenizers import Tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--capture", type=Path, nargs="+")
    inputs.add_argument("--fixed-prefix", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path(
        "/opt/deepseek-v41/model-storage/models/DeepSeek-V4-Flash-0731-REAP-K160"
    ))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output exists; refusing to overwrite evidence")
    tokenizer_path = args.model / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    probe_path = Path(
        "/opt/deepseek-v41/archive/framework-src/vllm-rdna-v031/tools/rdna/port_v031/concurrency_probe.py"
    )
    probe_sha = hashlib.sha256(probe_path.read_bytes()).hexdigest()
    spec = importlib.util.spec_from_file_location("ref50_preserved_comparator", probe_path)
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    thresholds = argparse.Namespace(
        repeat_lp_slack=0.5, max_lp_drop=1.5, fail_nats=1.0, tie_nats=0.2
    )

    def describe(token):
        if not token.startswith("token_id:"):
            raise ValueError("Capture does not contain explicit token IDs")
        number = int(token.removeprefix("token_id:"))
        return {"id": number, "piece": tokenizer.id_to_token(number),
                "decoded": tokenizer.decode([number], skip_special_tokens=False)}

    if args.fixed_prefix:
        report = {"scope": "One-token prefill, not reconstructed autoregressive KV state",
                  "tokenizer_sha256": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
                  "runs": []}
        for path in args.fixed_prefix:
            content = path.read_bytes()
            records = [json.loads(line) for line in content.splitlines()]
            provenance = records[0]
            run = {"capture": str(path), "sha256": hashlib.sha256(content).hexdigest(),
                   "input_ids": provenance["input_ids"], "requests": [], "selected_counts": {}}
            for wave in records:
                if wave.get("kind") != "wave":
                    continue
                for index, response in enumerate(wave["responses"]):
                    choice = response["choices"][0]
                    selected = choice["logprobs"]["tokens"][0]
                    top = choice["logprobs"]["top_logprobs"][0]
                    run["selected_counts"][selected] = run["selected_counts"].get(selected, 0) + 1
                    run["requests"].append({
                        "repeat": wave["repeat"], "client_width": wave["width"], "index": index,
                        "selected": describe(selected), "top_logprobs": top,
                        "selected_is_top1": selected in top and top[selected] == max(top.values()),
                        "prompt_tokens_match_input_ids": response["usage"]["prompt_tokens"] == len(run["input_ids"]),
                        "finish_reason": choice["finish_reason"],
                    })
            if records[-1].get("kind") != "run-completed":
                raise ValueError("Missing fixed-prefix completion marker")
            report["runs"].append(run)
            print(json.dumps({
                "capture": str(path), "input_tokens": len(run["input_ids"]),
                "request_count": len(run["requests"]),
                "selected_counts": {describe(t)["decoded"]: count for t, count in run["selected_counts"].items()},
                "all_selected_top1": all(r["selected_is_top1"] for r in run["requests"]),
                "all_prompt_counts_match": all(r["prompt_tokens_match_input_ids"] for r in run["requests"]),
            }), flush=True)
        with args.output.open("x") as output:
            output.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        return

    report = {
        "tokenizer_sha256": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
        "scope": "Default unchanged probe: 8 solo, 8 solo2, 8 together, 16 churn, 4 longsolo, 4 long",
        "comparator_replay_scope": "Divergent pairs only; transcripts remain authoritative for complete gate results",
        "runs": [],
    }
    for path in args.capture:
        content = path.read_bytes()
        records = [json.loads(line) for line in content.splitlines()]
        if records[0].get("probe_sha256") != probe_sha:
            raise ValueError("Captured comparator identity does not match current comparator")
        if records[-1].get("kind") != "run-completed":
            raise ValueError("Capture lacks an original comparator completion marker")
        responses = [r for r in records if r.get("kind") == "response"]
        if len(responses) != 48 or any(r.get("kind") == "request-error" for r in records):
            raise ValueError(f"Incomplete/non-default response sequence: {path}")
        solo = responses[:8]
        if [r["prompt"] for r in responses[8:16]] != [r["prompt"] for r in solo]:
            raise ValueError("Solo2 ordering does not match solo")
        run = {"capture": str(path), "sha256": hashlib.sha256(content).hexdigest(),
               "terminal": [r for r in records if r.get("kind", "").startswith("run-")],
               "divergences": []}
        segments = (("solo2", 8, 16), ("together", 16, 24),
                    ("churn", 24, 40), ("long", 44, 48))
        for phase, start, stop in segments:
            refs = responses[40:44] if phase == "long" else solo
            for order, got in enumerate(responses[start:stop]):
                matches = [(i, r) for i, r in enumerate(refs) if r["prompt"] == got["prompt"]]
                if len(matches) != 1:
                    raise ValueError("Ambiguous/unmatched prompt")
                index, ref = matches[0]
                a, b = ref["result"], got["result"]
                limit = min(len(a["tokens"]), len(b["tokens"]))
                position = next((j for j in range(limit) if a["tokens"][j] != b["tokens"][j]), None)
                if position is None:
                    if len(a["tokens"]) < len(b["tokens"]):
                        raise ValueError("Unexpected continuation-length mismatch")
                    continue
                x, y = a["tokens"][position], b["tokens"][position]
                ref_top, got_top = a["top"][position], b["top"][position]
                margin = ref_top[x] - ref_top[y] if x in ref_top and y in ref_top else None
                prefix = a["tokens"][:position]
                same_solo2_flip = False
                noise_position = None
                if phase != "long":
                    repeat = responses[8 + index]["result"]["tokens"]
                    noise_position = probe.first_divergence(a, responses[8 + index]["result"])
                    same_solo2_flip = (len(repeat) > position
                                      and repeat[:position] == prefix and repeat[position] == y)
                status, detail = probe.compare(a, b, thresholds, noise_position)
                if probe.mean(b["lps"]) < -2.5:
                    status = "FAIL"
                item = {
                    "phase": phase, "prompt_index": index, "phase_response_order": order,
                    "prompt": ref["prompt"] if phase != "long" else ref["prompt"][:100],
                    "zero_based_generated_position": position,
                    "shared_prefix_token_ids": [int(t.removeprefix("token_id:")) for t in prefix],
                    "shared_prefix_text": tokenizer.decode(
                        [int(t.removeprefix("token_id:")) for t in prefix], skip_special_tokens=False
                    ),
                    "reference_token": describe(x), "observed_token": describe(y),
                    "reference_top_logprobs": ref_top, "observed_top_logprobs": got_top,
                    "reference_margin_nats": margin,
                    "observed_missing_from_reference_top5": y not in ref_top,
                    "same_solo2_flip": same_solo2_flip,
                    "original_probe_noise_position_match": noise_position == position,
                    "original_probe_status": status, "original_probe_detail": detail,
                    "reference_selected_logprob": ref_top.get(x),
                    "reference_alternative_logprob": ref_top.get(y),
                    "observed_reference_token_logprob": got_top.get(x),
                    "observed_selected_logprob": got_top.get(y),
                    "reference_selected_is_top1": x in ref_top and ref_top[x] == max(ref_top.values()),
                    "observed_selected_is_top1": y in got_top and got_top[y] == max(got_top.values()),
                    "reference_text": a["text"], "observed_text": b["text"],
                    "reference_http_interval": [ref["started_monotonic"], ref["ended_monotonic"]],
                    "observed_http_interval": [got["started_monotonic"], got["ended_monotonic"]],
                    "warning": "HTTP overlap does not identify engine batch partition or per-token time",
                }
                run["divergences"].append(item)
                if status == "FAIL":
                    print(json.dumps({"capture": str(path), **{k: item[k] for k in (
                        "phase", "prompt_index", "zero_based_generated_position",
                        "reference_token", "observed_token", "reference_margin_nats",
                        "reference_selected_is_top1", "observed_selected_is_top1",
                        "prompt", "shared_prefix_text", "reference_selected_logprob",
                        "reference_alternative_logprob", "observed_reference_token_logprob",
                        "observed_selected_logprob", "original_probe_status",
                    )}}), flush=True)
        report["runs"].append(run)
    with args.output.open("x") as output:
        output.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
