import os

import torch
import torch.distributed as dist


def main() -> None:
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29672")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    print("count", torch.cuda.device_count(), "arch", torch.cuda.get_arch_list(), flush=True)
    torch.cuda.set_device(0)
    print("pre", torch.tensor(-float("inf"), device="cuda"), flush=True)
    dist.init_process_group("nccl", rank=0, world_size=1)
    print("dist-ok", flush=True)
    import fd_rdna2  # noqa: F401
    import vllm  # noqa: F401

    print("imports-ok", flush=True)
    print("post", torch.tensor(-float("inf"), device="cuda"), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

