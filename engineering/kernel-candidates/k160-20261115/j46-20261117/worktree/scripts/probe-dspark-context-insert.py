"""Exercise the actual DSpark context writer on gfx1030 before model loading."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from vllm.models.deepseek_v4.amd.dspark import _insert_context_kv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output exists")
    source = Path(
        "/opt/deepseek-v41/archive/framework-src/vllm-rdna-v031/tests/"
        "kernels/attention/rdna/dsv4/test_kv_insert.py"
    )
    spec = importlib.util.spec_from_file_location("ref50_context_reference", source)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    artifact = {
        "device": torch.cuda.get_device_name(0), "dtype": "bfloat16",
        "reference_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "note": "Synthetic context KV, real DSpark helper; no full draft/model validation",
        "cases": [], "complete": False,
    }
    with args.output.open("x") as output:
        try:
            for n in (1, 37, 130, 512):
                block_size, heads, padded = 64, 16, 64
                blocks = (n + block_size - 1) // block_size + 3
                q, kv, cache, slots, _, _ = reference._make_inputs(
                    torch.bfloat16, n, heads, block_size, blocks, n,
                    False, True, seed=n,
                )
                q.zero_()
                positions = ((torch.arange(n, device="cuda") * 337 + 59000) % 65536).long()
                cos_sin = reference._cos_sin_cache(65536).cuda()
                _, expected = reference._reference(
                    q, kv, cache, slots, positions, cos_sin,
                    padded, block_size, True, True,
                )
                original = cache.cpu().clone()
                attn = SimpleNamespace(
                    swa_cache_layer=SimpleNamespace(kv_cache=cache, block_size=block_size),
                    rotary_emb=SimpleNamespace(cos_sin_cache=cos_sin),
                    n_local_heads=heads, head_dim=512, padded_heads=padded, eps=reference.EPS,
                )
                _insert_context_kv(attn, kv, positions, slots)
                torch.cuda.synchronize()
                actual = cache.cpu()
                # The last scale byte in each slot is padding, not read as a scale.
                payload = torch.zeros_like(expected, dtype=torch.bool)
                nope = payload.clone()
                rope = payload.clone()
                scales = payload.clone()
                for slot in slots.cpu().tolist():
                    if slot < 0:
                        continue
                    blk, off = divmod(slot, block_size)
                    base = off * 576
                    nope[blk, base:base + 448] = True
                    rope[blk, base + 448:base + 576] = True
                    sbase = block_size * 576 + off * 8
                    scales[blk, sbase:sbase + 7] = True
                    payload[blk, base:base + 576] = True
                    payload[blk, sbase:sbase + 8] = True
                delta = actual != expected
                actual_rope = actual[rope].contiguous().view(torch.bfloat16)
                expected_rope = expected[rope].contiguous().view(torch.bfloat16)
                rope_ulp = (
                    actual_rope.view(torch.int16).int()
                    - expected_rope.view(torch.int16).int()
                ).abs()
                case = {
                    "rows": n, "context_position_min": int(positions.min().item()),
                    "context_position_max": int(positions.max().item()),
                    "cache_byte_mismatches": int(delta.sum().item()),
                    "nope_byte_mismatches": int((delta & nope).sum().item()),
                    "rope_byte_mismatches": int((delta & rope).sum().item()),
                    "max_rope_bf16_ulp_delta": int(rope_ulp.max().item()),
                    "max_rope_abs_delta": float((actual_rope.float() - expected_rope.float()).abs().max().item()),
                    "used_scale_byte_mismatches": int((delta & scales).sum().item()),
                    "outside_insert_slots_changed": int(((actual != original) & ~payload).sum().item()),
                }
                artifact["cases"].append(case)
                print(json.dumps(case), flush=True)
            artifact["complete"] = True
        except (RuntimeError, AttributeError, ValueError) as exc:
            artifact["error"] = repr(exc)
            raise
        finally:
            output.write(json.dumps(artifact, indent=2) + "\n")


if __name__ == "__main__":
    main()
