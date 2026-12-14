"""Inventory draft weight names without loading tensors or executing a model."""

import argparse
import hashlib
import json
import re
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output exists; refusing to overwrite evidence")
    config_path = args.model / "config.json"
    index_path = args.model / "model.safetensors.index.json"
    config_bytes, index_bytes = config_path.read_bytes(), index_path.read_bytes()
    config = json.loads(config_bytes)
    weights = json.loads(index_bytes)["weight_map"]
    stages = sorted({int(match.group(1)) for name in weights
                     if (match := re.match(r"^mtp\.(\d+)\.", name))})
    report = {
        "model": str(args.model), "model_type": config.get("model_type"),
        "architectures": config.get("architectures"),
        "num_nextn_predict_layers": config.get("num_nextn_predict_layers"),
        "dspark_block_size": config.get("dspark_block_size"),
        "dspark_target_layer_ids": config.get("dspark_target_layer_ids"),
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "index_sha256": hashlib.sha256(index_bytes).hexdigest(),
        "scope": "Manifest names only; shard headers, shapes, bytes and runtime compatibility unverified",
        "stages": [],
    }
    for stage in stages:
        prefix = f"mtp.{stage}."
        names = [name for name in weights if name.startswith(prefix)]
        classic = ("enorm.weight", "hnorm.weight", "e_proj.weight", "h_proj.weight")
        stage_projection = ("main_norm.weight", "main_proj.weight")
        report["stages"].append({
            "stage": stage, "manifest_tensor_count": len(names),
            "shards": sorted({weights[name] for name in names}),
            "classic_mtp_names_present": [name for name in classic if prefix + name in weights],
            "classic_mtp_names_missing": [name for name in classic if prefix + name not in weights],
            "stage_projection_names_present": [name for name in stage_projection if prefix + name in weights],
        })
    with args.output.open("x") as output:
        output.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
