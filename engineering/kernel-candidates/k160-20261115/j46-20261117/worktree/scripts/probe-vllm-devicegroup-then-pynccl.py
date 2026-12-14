import os
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def run(rank: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = os.environ.get("MASTER_PORT", "29675")
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = "2"

    torch.cuda.set_device(rank)
    dist.init_process_group("gloo", rank=rank, world_size=2, timeout=timedelta(seconds=120))
    device_group = dist.new_group([0, 1], backend="nccl", timeout=timedelta(seconds=120))
    cpu_group = dist.new_group([0, 1], backend="gloo", timeout=timedelta(seconds=120))

    warm = torch.ones(1, device=f"cuda:{rank}") * (rank + 1)
    dist.all_reduce(warm, group=device_group)
    torch.cuda.synchronize()
    print(f"rank={rank} torch_nccl={warm.item()}", flush=True)

    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

    comm = PyNcclCommunicator(cpu_group, torch.device(f"cuda:{rank}"))
    x = torch.ones(1, device=f"cuda:{rank}") * (rank + 1)
    y = comm.all_reduce(x)
    torch.cuda.synchronize()
    print(f"rank={rank} pynccl_disabled={comm.disabled} pynccl={y.item()}", flush=True)

    comm.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    print("count", torch.cuda.device_count(), "arch", torch.cuda.get_arch_list(), flush=True)
    mp.spawn(run, nprocs=2, join=True)
