import os
from dataclasses import dataclass
import torch
import torch.distributed as dist


@dataclass
class DDPContext:
    rank: int
    local_rank: int
    world_size: int
    device: torch.device

    @property
    def is_master(self) -> bool:
        return self.rank == 0


def init_ddp() -> DDPContext:
    if "RANK" not in os.environ:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        return DDPContext(rank=0, local_rank=0, world_size=1, device=device)

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    dist.init_process_group(backend="nccl", device_id=device)
    return DDPContext(rank=rank, local_rank=local_rank, world_size=world_size, device=device)


def cleanup_ddp() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()