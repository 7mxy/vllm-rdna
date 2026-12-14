"""Compare preserved rank-local boundary tensors on CPU without a live server."""

import argparse
import hashlib
import json
from pathlib import Path

import torch


def delta(a, b):
    if a.shape != b.shape:
        raise ValueError("Tensor shape mismatch")
    return {"different": int((a != b).sum()), "elements": a.numel(),
            "max_abs": float((a - b).abs().max()),
            "mean_abs": float((a - b).abs().mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--head-oracle-model", type=Path)
    parser.add_argument("--model-config", type=Path, default=Path(
        "/opt/deepseek-v41/model-storage/models/DeepSeek-V4-Flash-0731-REAP-K160/config.json"
    ))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output exists")
    source_summary = json.loads((args.captures / "summary.json").read_text())
    if not source_summary.get("complete"):
        raise ValueError("Input capture did not complete")
    config_bytes = args.model_config.read_bytes()
    config_sha = hashlib.sha256(config_bytes).hexdigest()
    if config_sha != source_summary.get("model_config_sha256"):
        raise ValueError("Model config does not match the capture provenance")
    vocab_size = json.loads(config_bytes)["vocab_size"]
    report = {"scope": "CPU comparison of saved float32 casts, not first-layer/root-cause proof",
              "model_config_sha256": config_sha,
              "cases": []}
    oracle_weights = None
    probe_ids = (16, 295, 12604)
    if args.head_oracle_model is not None:
        from safetensors import safe_open

        if hashlib.sha256((args.head_oracle_model / "config.json").read_bytes()).hexdigest() != config_sha:
            raise ValueError("Head-oracle checkpoint config does not match the capture")
        index_bytes = (args.head_oracle_model / "model.safetensors.index.json").read_bytes()
        index = json.loads(index_bytes)
        shard = index["weight_map"]["head.weight"]
        with safe_open(args.head_oracle_model / shard, framework="pt", device="cpu") as source:
            head = source.get_slice("head.weight")
            weights = torch.cat([head[t:t + 1, :] for t in probe_ids])
        if weights.dtype != torch.bfloat16:
            raise ValueError("Oracle only supports this checkpoint's unquantized BF16 head")
        oracle_weights = weights.double()
        report["head_oracle"] = {
            "scope": "Three checkpoint weight rows, CPU float64 dot rounded once to BF16",
            "shard": shard, "tensor": "head.weight", "token_ids": probe_ids,
            "index_sha256": hashlib.sha256(index_bytes).hexdigest(),
            "selected_weight_bytes_sha256": hashlib.sha256(weights.view(torch.uint8).numpy().tobytes()).hexdigest(),
        }
    first_hidden = None
    for item in source_summary["cases"]:
        index = item["case"]
        directory = args.captures / f"case-{index:02d}" / "dump"
        hidden = [torch.load(directory / f"vllm_logits_input_rank{rank}.pt",
                             map_location="cpu", weights_only=True) for rank in range(4)]
        logits = [torch.load(directory / f"vllm_logits_local_rank{rank}.pt",
                             map_location="cpu", weights_only=True) for rank in range(4)]
        gathered = torch.load(directory / "vllm_logits_gathered_rank0.pt",
                              map_location="cpu", weights_only=True)
        response = json.loads((directory.parent / "response.json").read_text())
        choice = response["choices"][0]
        selected_id = int(choice["logprobs"]["tokens"][0].removeprefix("token_id:"))
        if gathered.shape[0] != 1 or gathered.shape[1] < vocab_size:
            raise ValueError("Unexpected gathered-logit shape")
        # The existing processor removes vocabulary padding after its dump.
        valid_logits = gathered[:, :vocab_size]
        cpu_logprobs = torch.log_softmax(valid_logits.double(), dim=-1)
        observed_top = choice["logprobs"]["top_logprobs"][0]
        max_lp_delta = max(abs(float(cpu_logprobs[0, int(token.removeprefix("token_id:"))]) - value)
                           for token, value in observed_top.items())
        row = {
            "case": index, "selected_token": item["selected_token"],
            "cross_rank_hidden_delta_vs_rank0": [delta(t, hidden[0]) for t in hidden],
            "gathered_equals_concatenated_local": torch.equal(gathered, torch.cat(logits, dim=-1)),
            "api_selected_matches_gathered_argmax": selected_id == int(valid_logits.argmax()),
            "api_top_logprobs_max_abs_delta_vs_cpu_fp64": max_lp_delta,
        }
        if first_hidden is None:
            first_hidden = hidden
        row["cross_request_hidden_delta_vs_case0"] = [delta(a, b)
                                                       for a, b in zip(hidden, first_hidden, strict=True)]
        if oracle_weights is not None:
            expected = hidden[0].double() @ oracle_weights.t()
            rounded = expected.to(torch.bfloat16).float()
            actual = logits[0][:, list(probe_ids)]
            row["rank0_head_oracle"] = {
                "fp64_dot": expected.tolist(), "bf16_rounded": rounded.tolist(),
                "actual_local_logits": actual.tolist(),
                "max_abs_delta_from_bf16_reference": float((actual - rounded).abs().max()),
            }
        report["cases"].append(row)
        if oracle_weights is not None:
            print(json.dumps({
                "case": index, **row["rank0_head_oracle"],
                "api_argmax_matches": row["api_selected_matches_gathered_argmax"],
                "api_lp_max_abs_delta": max_lp_delta,
            }), flush=True)
        else:
            print(json.dumps(row), flush=True)
    with args.output.open("x") as output:
        json.dump(report, output, indent=2)


if __name__ == "__main__":
    main()
