"""Bounded serial selected-row stage capture through existing model hooks."""

import argparse
import hashlib
import json
import re
import urllib.request
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--prefix-capture", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:18320")
    parser.add_argument("--model", default="dsv4-flash")
    parser.add_argument("--layers", default="0,10,20,30,42")
    parser.add_argument("--cases", type=int, default=4)
    parser.add_argument("--batch-stages", default="")
    parser.add_argument("--full-layer-output", action="store_true")
    parser.add_argument("--capture-logits", action="store_true",
                        help="Also archive existing row-zero logits hooks; stop on divergence")
    parser.add_argument("--row", type=int, default=50)
    parser.add_argument("--model-config", type=Path, default=Path(
        "/opt/deepseek-v41/model-storage/models/DeepSeek-V4-Flash-0731-REAP-K160/config.json"
    ))
    args = parser.parse_args()
    layers = {int(value) for value in args.layers.split(",")}
    batch_stages = {value for value in args.batch_stages.split(",") if value}
    config_bytes = args.model_config.read_bytes()
    config = json.loads(config_bytes)
    if not 1 <= args.cases <= 12 or not layers or not layers.issubset(range(43)):
        parser.error("Requires 1..12 cases and layer IDs in [0,42]")
    with args.prefix_capture.open() as source:
        prefix = json.loads(source.readline())["input_ids"]
    if len(prefix) != 51:
        parser.error("Requires the preserved 51-token prefix")
    if not 0 <= args.row < len(prefix) or (args.capture_logits and args.row != 0):
        parser.error("Capture row must be in the prefix; combined logits capture requires row 0")
    captures = args.run_dir / "stage-captures"
    captures.mkdir(exist_ok=False)
    work = args.run_dir / "dump-working"
    pattern = re.compile(r"vllm_(?:p\d+_)?(?:f\d+_)?L(\d+)(.*?)\.pt")
    total = 0

    def snapshot(destination):
        nonlocal total
        files = list(work.rglob("*")) if work.exists() else []
        if any(path.is_symlink() for path in files):
            raise RuntimeError("Unexpected symlink")
        if any(path.is_dir() for path in files):
            raise RuntimeError("Unexpected nested directory; preserving working dump")
        if any("shared_gate_up_weight" in path.name or "shared_down_weight" in path.name for path in files):
            raise RuntimeError("Unexpected model-weight dump; preserving working dump")
        sizes = [path.stat().st_size for path in files if path.is_file()]
        size = sum(sizes)
        total += size
        if size > 64 * 1024**2 or total > 512 * 1024**2 or len(sizes) > 1000:
            raise RuntimeError("Snapshot guard exceeded; preserving working directory")
        if work.exists():
            work.rename(destination)
        else:
            destination.mkdir()
        work.mkdir()
        return size

    artifact = {
        "scope": "Selected-stage diagnostics; only explicitly whitelisted stages cover the full prefix; not first-global-operation proof",
        "input_ids": prefix, "prefix_sha256": hashlib.sha256(json.dumps(prefix).encode()).hexdigest(),
        "sampled_layers": sorted(layers), "cases": [], "complete": False,
        "requested_cases": args.cases, "capture_row": args.row,
        "capture_logits": args.capture_logits,
        "batch_stages": sorted(batch_stages), "full_layer_output": args.full_layer_output,
        "model_config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "effective_compress_ratios": {str(layer): max(1, config["compress_ratios"][layer])
                                       for layer in sorted(layers)},
        "observer_effect": "Conditional reconstruction work and synchronous CPU saves perturb execution",
    }
    reference = reference_logits = None
    expected_logits = {f"vllm_logits_{kind}_rank{rank}.pt"
                       for kind in ("input", "local") for rank in range(4)}
    expected_logits.add("vllm_logits_gathered_rank0.pt")
    try:
        artifact["startup_dump_bytes"] = snapshot(captures / "startup")
        for index in range(args.cases):
            case = captures / f"case-{index:02d}"
            case.mkdir()
            request = urllib.request.Request(
                args.base_url + "/v1/completions",
                json.dumps({
                    "model": args.model, "prompt": prefix, "temperature": 0,
                    "max_tokens": 1, "ignore_eos": True, "logprobs": 10,
                    "return_tokens_as_token_ids": True,
                }).encode(), {"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(request, timeout=180) as response:
                payload = json.load(response)
            with (case / "response.json").open("x") as output:
                json.dump(payload, output, indent=2)
            size = snapshot(case / "dump")
            tensors, manifest, recon_layers, logits = {}, {}, set(), {}
            for path in sorted((case / "dump").iterdir()):
                if args.capture_logits and path.name in expected_logits:
                    if not path.is_file() or path.stat().st_size > 4 * 1024**2:
                        raise RuntimeError("Invalid logits file")
                    value = torch.load(path, map_location="cpu", weights_only=True)
                    if not isinstance(value, torch.Tensor) or value.ndim != 2 or value.shape[0] != 1:
                        raise RuntimeError("Expected one-row logits boundary")
                    if not bool(torch.isfinite(value).all()):
                        raise RuntimeError("Nonfinite logits boundary")
                    logits[path.name] = value
                    continue
                match = pattern.fullmatch(path.name)
                file_limit = (4 if batch_stages or args.full_layer_output else 2) * 1024**2
                if not path.is_file() or match is None or path.stat().st_size > file_limit:
                    raise RuntimeError(f"Unexpected stage file: {path.name}")
                if "shared_gate_up_weight" in path.name or "shared_down_weight" in path.name:
                    raise RuntimeError("Unexpected model-weight dump retained, stopping")
                layer, suffix = int(match[1]), match[2].lstrip("_")
                key = f"L{layer:02d}:{suffix or 'recon'}"
                if key in tensors or layer not in range(43):
                    raise RuntimeError("Duplicate forward/stage or out-of-range layer")
                tensor = torch.load(path, map_location="cpu", weights_only=True)
                full = suffix in batch_stages or (not suffix and args.full_layer_output)
                expected_rows = len(prefix) if full else 1
                if not isinstance(tensor, torch.Tensor) or tensor.ndim < 1 or tensor.shape[0] != expected_rows:
                    raise RuntimeError(f"Expected {expected_rows} captured rows: {path.name}")
                tensors[key] = tensor
                manifest[key] = {"file": path.name, "shape": list(tensor.shape),
                                 "finite": bool(torch.isfinite(tensor).all()),
                                 "input_positions": list(range(len(prefix))) if full else [args.row],
                                 "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                if suffix == "topk_indices" and config["compress_ratios"][layer] != 4:
                    manifest[key]["semantic_note"] = (
                        "Shared C4 workspace, not active selected indices for this layer mode; do not infer causality from changes"
                    )
                if not suffix:
                    recon_layers.add(layer)
            if recon_layers != layers:
                raise RuntimeError(f"Sampled reconstruction layers mismatch: {sorted(recon_layers)}")
            missing_full_stages = [f"L{layer:02d}:{stage}" for layer in sorted(layers)
                                   for stage in sorted(batch_stages)
                                   if f"L{layer:02d}:{stage}" not in tensors]
            if missing_full_stages:
                raise RuntimeError(f"Requested full-prefix stage files missing: {missing_full_stages}")
            row = {"case": index, "dump_bytes": size, "file_count": len(tensors),
                   "selected_token": payload["choices"][0]["logprobs"]["tokens"][0],
                   "usage": payload["usage"], "manifest": manifest, "differences": {}}
            if args.capture_logits:
                if logits.keys() != expected_logits:
                    raise RuntimeError("Missing logits boundary files")
                gathered = logits["vllm_logits_gathered_rank0.pt"]
                local = torch.cat([logits[f"vllm_logits_local_rank{r}.pt"] for r in range(4)], dim=-1)
                if not torch.equal(gathered, local):
                    raise RuntimeError("Logits assembly mismatch")
                if reference_logits is None:
                    reference_logits = gathered
                row["pre_softmax_logits"] = {
                    "changed_elements_vs_case0": int((gathered != reference_logits).sum()),
                    "max_abs_vs_case0": float((gathered - reference_logits).abs().max()),
                    "argmax": int(gathered[0, :config["vocab_size"]].argmax()),
                    "dtype_stored": str(gathered.dtype),
                }
            if reference is None:
                reference = tensors
            if tensors.keys() != reference.keys():
                row["missing_stage_keys"] = sorted(reference.keys() - tensors.keys())
                row["added_stage_keys"] = sorted(tensors.keys() - reference.keys())
                artifact["cases"].append(row)
                raise RuntimeError("Stage keys changed across identical serial requests")
            for key, actual in tensors.items():
                expected = reference[key]
                if actual.shape != expected.shape:
                    row["shape_mismatch"] = {"stage": key, "actual": list(actual.shape),
                                             "reference": list(expected.shape)}
                    artifact["cases"].append(row)
                    raise RuntimeError("Stage shape changed")
                count = int((actual != expected).sum())
                if count:
                    finite = bool(torch.isfinite(actual).all() and torch.isfinite(expected).all())
                    row["differences"][key] = {"changed_elements": count,
                                               "max_abs": float((actual - expected).abs().max()) if finite else None,
                                               "changed_input_positions": [
                                                   manifest[key]["input_positions"][r]
                                                   for r in (actual != expected).reshape(actual.shape[0], -1).any(dim=-1).nonzero().flatten().tolist()
                                               ]}
            artifact["cases"].append(row)
            changed_recon = sorted(int(k[1:3]) for k in row["differences"] if k.endswith(":recon"))
            source_order = ("attn_post_mix", "attn_comb_mix", "attn_in", "attn_out", "post_attn",
                            "ffn_post_mix", "ffn_comb_mix", "ffn_in", "ffn_out", "recon")
            activation_order = ("attn_in", "attn_out", "post_attn", "ffn_in", "ffn_out", "recon")
            print(json.dumps({"case": index, "files": len(tensors), "bytes": size,
                              "selected": row["selected_token"], "changed_recon_layers": changed_recon,
                              "earliest_sampled_recon_difference": min(changed_recon) if changed_recon else None,
                              "changed_stages": len(row["differences"]),
                              "first_recorded_change_by_layer": {
                                  str(layer): next((stage for stage in source_order if f"L{layer:02d}:{stage}" in row["differences"]), None)
                                  for layer in sorted(layers)},
                              "first_activation_change_by_layer": {
                                  str(layer): next((stage for stage in activation_order if f"L{layer:02d}:{stage}" in row["differences"]), None)
                                  for layer in sorted(layers)}}), flush=True)
            if payload["usage"]["prompt_tokens"] != len(prefix):
                raise RuntimeError("Unexpected prompt token count")
            if args.capture_logits and row["pre_softmax_logits"]["changed_elements_vs_case0"]:
                artifact["stop_reason"] = "pre_softmax_logit_divergence_reproduced"
                break
        artifact.setdefault("stop_reason", "bounded_attempts_exhausted")
        artifact["complete"] = True
    except (OSError, RuntimeError, ValueError, KeyError, IndexError) as exc:
        artifact["error"] = repr(exc)
        raise
    finally:
        artifact["total_dump_bytes"] = total
        with (captures / "summary.json").open("x") as output:
            json.dump(artifact, output, indent=2)


if __name__ == "__main__":
    main()
