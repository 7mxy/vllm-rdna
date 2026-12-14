#!/usr/bin/env python3
"""Isolated, lock-guarded head reproducer; NEVER stops production.

Run only after an explicitly authorized stop/drain/exclusive-ownership procedure.
This tests recorded native corrected row -> shared vocabulary head, not a new
target/drafter residency or a claim of TP4 equivalence. No CPU scorer import.
"""
import argparse
import fcntl
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--authorized-isolated', action='store_true', required=True)
    ap.add_argument('--capture', type=Path, required=True)
    ap.add_argument('--head', type=Path, default=Path('/opt/deepseek-v41/model-storage/models/V41-IQ2XS-hybrid-local/kp-dense.safetensors'))
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--repeat', type=int, default=3, choices=range(1,9))
    args = ap.parse_args()
    # Acquire the established FOUR-GPU lock BEFORE importing torch/HIP.
    # No alternate lock, waiting loop, service mutation, or inherited permission.
    with open('/tmp/dsv4-v620-performance.lock', 'r+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('GPU owner active; refusing experiment without touching HIP')
        import torch
        import torch.nn.functional as F
        from safetensors import safe_open
        if torch.cuda.device_count() != 4:
            raise RuntimeError('expected exclusive four-GPU V620 environment')
        torch.set_num_threads(8)
        sample = torch.load(args.capture, map_location='cpu', weights_only=True)
        row = sample['activations']['hidden_correction'][0]['output'][:, 1].contiguous()
        with safe_open(args.head, framework='pt', device='cpu') as weights:
            head = weights.get_tensor('head.weight')
        with torch.inference_mode():
            cpu = F.linear(row.float(), head.float())
            values, ids = cpu.topk(10, dim=-1)
            result = dict(capture=str(args.capture), native_proposals=sample['proposals'].tolist(),
                cpu_fp32=dict(ids=ids.tolist(), logits=values.tolist()), gpu=[])
            for dtype in (torch.bfloat16, torch.float32):
                gpu_head = head.to(device='cuda:0', dtype=dtype)
                gpu_row = row.to(device='cuda:0', dtype=dtype)
                for repeat in range(args.repeat):
                    output = F.linear(gpu_row, gpu_head).float().cpu()
                    vals, top = output.topk(10, dim=-1)
                    result['gpu'].append(dict(dtype=str(dtype), repeat=repeat,
                        ids=top.tolist(), logits=vals.tolist(),
                        max_abs_vs_cpu_fp32=float((output-cpu).abs().max())))
                del gpu_head, gpu_row
                torch.cuda.empty_cache()
            args.out.write_text(json.dumps(result, indent=2))
        # Foreground bounded process releases context on exit and lock afterward.


if __name__ == '__main__':
    main()
