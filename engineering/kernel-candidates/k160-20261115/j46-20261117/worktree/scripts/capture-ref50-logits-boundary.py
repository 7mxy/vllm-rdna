"""Bounded serial fixed-prefix capture using existing logits dump hooks only.

No model/kernel changes. Debug I/O perturbs scheduling; this is not a benchmark.
"""

import argparse
import datetime
import hashlib
import json
import urllib.request
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--prefix-capture", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:18320")
    parser.add_argument("--model", default="dsv4-flash")
    parser.add_argument("--model-dir", type=Path, default=Path(
        "/opt/deepseek-v41/model-storage/models/DeepSeek-V4-Flash-0731-REAP-K160"
    ))
    parser.add_argument("--cases", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.cases <= 8:
        parser.error("cases must be in [1,8]")
    with args.prefix_capture.open() as source:
        prefix = json.loads(source.readline())["input_ids"]
    if len(prefix) != 51:
        parser.error("This bounded experiment requires the preserved 51-token input")
    config_bytes = (args.model_dir / "config.json").read_bytes()
    vocab_size = json.loads(config_bytes)["vocab_size"]
    captures = args.run_dir / "logits-captures"
    captures.mkdir(exist_ok=False)
    work = args.run_dir / "dump-working"
    expected = {f"vllm_logits_{kind}_rank{rank}.pt"
                for kind in ("input", "local") for rank in range(4)}
    expected.add("vllm_logits_gathered_rank0.pt")
    total_bytes = 0

    def snapshot(destination):
        nonlocal total_bytes
        files = list(work.rglob("*")) if work.exists() else []
        if any(p.is_symlink() for p in files):
            raise RuntimeError("Unexpected symlink in fresh diagnostic output")
        size = sum(p.stat().st_size for p in files if p.is_file())
        total_bytes += size
        if size > 64 * 1024**2 or total_bytes > 128 * 1024**2:
            raise RuntimeError("Diagnostic size guard exceeded; preserving working directory")
        if work.exists():
            work.rename(destination)
        else:
            destination.mkdir()
        work.mkdir()
        return size

    def load(directory, name):
        return torch.load(directory / name, map_location="cpu", weights_only=True)

    artifact = {
        "scope": "Serial one-token requests, stored FP32 casts from existing logits hooks",
        "prefix_capture": str(args.prefix_capture), "input_ids": prefix,
        "prefix_sha256": hashlib.sha256(json.dumps(prefix).encode()).hexdigest(),
        "model_config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "requested_cases": args.cases, "complete": False, "cases": [],
    }
    first_inputs = first_logits = None
    try:
        artifact["startup_dump_bytes"] = snapshot(captures / "startup")
        for index in range(args.cases):
            case = captures / f"case-{index:02d}"
            case.mkdir()
            body = {
                "model": args.model, "prompt": prefix, "temperature": 0,
                "max_tokens": 1, "ignore_eos": True, "logprobs": 10,
                "return_tokens_as_token_ids": True,
            }
            request = urllib.request.Request(
                args.base_url + "/v1/completions", json.dumps(body).encode(),
                {"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(request, timeout=120) as response:
                payload = json.load(response)
            with (case / "response.json").open("x") as output:
                json.dump(payload, output, indent=2)
            size = snapshot(case / "dump")
            found = {p.name for p in (case / "dump").iterdir() if p.is_file()}
            if found != expected:
                raise RuntimeError(f"Unexpected diagnostic files: {sorted(found ^ expected)}")
            inputs = [load(case / "dump", f"vllm_logits_input_rank{rank}.pt")
                      for rank in range(4)]
            logits = [load(case / "dump", f"vllm_logits_local_rank{rank}.pt")
                      for rank in range(4)]
            gathered = load(case / "dump", "vllm_logits_gathered_rank0.pt")
            selected = payload["choices"][0]["logprobs"]["tokens"][0]
            row = {
                "case": index, "selected_token": selected, "dump_bytes": size,
                "utc": datetime.datetime.now(datetime.UTC).isoformat(),
                "usage": payload["usage"], "hidden_shapes": [list(t.shape) for t in inputs],
                "local_logit_shapes": [list(t.shape) for t in logits],
                "gathered_shape": list(gathered.shape),
                "rank_hidden_equal_to_rank0": [torch.equal(t, inputs[0]) for t in inputs],
                "gathered_equals_rank_concatenation": torch.equal(gathered, torch.cat(logits, dim=-1)),
                "gathered_argmax_id": int(gathered[:, :vocab_size].argmax()),
                "gathered_probe_logits": {str(t): float(gathered[0, t]) for t in (16, 295, 12604)},
                "all_finite": all(bool(torch.isfinite(t).all()) for t in [*inputs, *logits, gathered]),
            }
            if first_inputs is not None:
                row["hidden_changed_elements_vs_case0"] = [int((a != b).sum())
                                                            for a, b in zip(inputs, first_inputs, strict=True)]
                row["hidden_max_abs_delta_vs_case0"] = [float((a - b).abs().max())
                                                         for a, b in zip(inputs, first_inputs, strict=True)]
                row["local_logits_changed_elements_vs_case0"] = [int((a != b).sum())
                                                                  for a, b in zip(logits, first_logits, strict=True)]
                row["local_logits_max_abs_delta_vs_case0"] = [float((a - b).abs().max())
                                                               for a, b in zip(logits, first_logits, strict=True)]
            else:
                first_inputs, first_logits = inputs, logits
            artifact["cases"].append(row)
            print(json.dumps(row), flush=True)
            if payload["usage"]["prompt_tokens"] != len(prefix):
                raise RuntimeError("Prompt token count mismatch")
        artifact["complete"] = True
    except (OSError, RuntimeError, ValueError, KeyError, IndexError) as exc:
        artifact["error"] = repr(exc)
        raise
    finally:
        artifact["total_dump_bytes"] = total_bytes
        with (captures / "summary.json").open("x") as output:
            json.dump(artifact, output, indent=2)


if __name__ == "__main__":
    main()
