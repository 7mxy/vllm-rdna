import os

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def run(rank: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = os.environ.get("MASTER_PORT", "29671")
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = "2"
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=2)
    x = torch.ones(1, device=f"cuda:{rank}") * (rank + 1)
    dist.all_reduce(x)
    torch.cuda.synchronize()
    print(f"rank={rank} value={x.item()}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    print("count", torch.cuda.device_count(), "arch", torch.cuda.get_arch_list(), flush=True)
    mp.spawn(run, nprocs=2, join=True)

