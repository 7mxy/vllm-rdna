"""Run existing four-rank correctness helpers, explicitly excluding timing loops."""

import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist


def main():
    source = Path(
        "/opt/deepseek-v41/archive/framework-src/vllm-rdna-v031/tools/rdna/port_v031/collective_probe.py"
    )
    spec = importlib.util.spec_from_file_location("ref50_collective_helpers", source)
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", timeout=datetime.timedelta(seconds=90))
    try:
        if dist.get_world_size() != 4:
            raise ValueError("Requires exactly four ranks")
        if rank == 0:
            print(json.dumps({
                "scope": "Raw torch.distributed correctness, not vLLM PYNCCL wrapper or model parity",
                "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "torch": torch.__version__, "hip_build": torch.version.hip,
                "architecture": torch.cuda.get_device_properties(rank).gcnArchName,
                "timing_benchmarks": False,
            }), flush=True)
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for rows in (1, 4, 51, 204, 512):
                shape = (rows, 4096)
                probe.check_all_reduce(shape, dtype)
                probe.check_all_gather(shape, dtype)
                probe.check_all_gather_list(shape, dtype)
                probe.check_rank_stacked_all_reduce(shape, dtype)
        # Illustrate rounding order separately from exact-integer transport.
        # A difference here is NOT automatically transport corruption.
        for dtype in (torch.bfloat16, torch.float32):
            for rows in (1, 51, 204):
                value = (1.0, -1.0, 2.0 ** -10, 2.0 ** -10)[rank]
                result = torch.full((rows, 4096), value, dtype=dtype, device="cuda")
                dist.all_reduce(result)
                torch.cuda.synchronize()
                observed = sorted(result.float().unique().cpu().tolist())
                if rank == 0:
                    print(json.dumps({
                        "kind": "cancellation_rounding_diagnostic", "rows": rows,
                        "dtype": str(dtype), "exact_real_sum": 2.0 ** -9,
                        "rank0_observed_values": observed,
                        "note": "Synthetic cancellation, not actual captured model partials",
                    }), flush=True)
        if rank == 0:
            print("COLLECTIVE_PROBE_COMPLETED: inspect bad= counters; process exit is not a blanket PASS", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
