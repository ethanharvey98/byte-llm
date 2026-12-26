import numpy as np
import torch


class ByteMemmapDataset:
    def __init__(self, bin_path: str, block_size: int, seed: int = 1337):
        self.data = np.memmap(bin_path, dtype=np.uint8, mode="r")
        self.block_size = block_size
        self.rng = np.random.default_rng(seed)

    def sample_batch(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        max_start = len(self.data) - self.block_size - 1
        if max_start <= 0:
            raise ValueError(f"Shard too small ({len(self.data)} bytes) for block_size={self.block_size}")
        ix = self.rng.integers(0, max_start, size=(batch_size,))
        x = np.stack([self.data[i : i + self.block_size] for i in ix])
        y = np.stack([self.data[i + 1 : i + 1 + self.block_size] for i in ix])
        return (
            torch.from_numpy(x.astype(np.int64)).to(device, non_blocking=True),
            torch.from_numpy(y.astype(np.int64)).to(device, non_blocking=True),
        )