"""Read-only server configuration query; persist only capacity fields, never credentials."""
import datetime
import json
from pathlib import Path
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent
keys = {"max_model_len", "max_num_seqs", "block_size", "num_gpu_blocks", "num_cpu_blocks",
        "kv_cache_memory_bytes", "gpu_memory_utilization", "cache_dtype", "sliding_window",
        "num_speculative_tokens", "max_num_batched_tokens", "max_position_embeddings"}


def select(value, prefix=""):
    result = {}
    if isinstance(value, dict):
        for key, item in value.items():
            path = prefix+"."+key if prefix else key
            if key in keys and isinstance(item, (int, float, str, bool, type(None))):
                result[path] = item
            elif isinstance(item, (dict, list)):
                result.update(select(item, path))
            elif key == "vllm_config" and isinstance(item, str) and item.lstrip().startswith("{"):
                result.update(select(json.loads(item), path))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            result.update(select(item, prefix+"."+str(index)))
    return result


observations = []
for base in ("http://127.0.0.1:18320", "http://127.0.0.1:18321"):
    try:
        with urllib.request.urlopen(base+"/server_info?config_format=json", timeout=5) as response:
            fields = select(json.load(response))
        observations.append(dict(base=base, fields=fields))
    except (urllib.error.URLError, ValueError) as exc:
        entry = dict(base=base, error=repr(exc))
        if isinstance(exc, urllib.error.HTTPError) and exc.code == 404:
            with urllib.request.urlopen(base+"/v1/models", timeout=5) as response:
                entry["model_card_fields"] = select(json.load(response))
            entry["fallback"] = "Public model card; does not expose allocated KV block count."
        observations.append(entry)
now = datetime.datetime.now(datetime.timezone.utc)
report = dict(utc=now.isoformat(), observations=observations,
    interpretation="Per-request max_model_len is distinct from a shared KV pool. Hybrid cache grouping, "
    "lookahead, active sequences and output tokens must be accounted for before claiming a450K prompt fits. "
    "No model request or configuration change was made.")
output = ROOT / ("CONTEXT-CAPACITY-"+now.strftime("%Y%m%dT%H%M%SZ")+".json")
with output.open("x") as stream:
    json.dump(report, stream, indent=2)
print(json.dumps(dict(evidence=str(output), **report)), flush=True)
