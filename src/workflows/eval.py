import math
import torch
import torch.distributed as dist
import torch.nn.functional as F

from src.data.memmap import ByteMemmapDataset


@torch.no_grad()
def evaluate_bpb(
    model: torch.nn.Module,
    val_dataset: ByteMemmapDataset,
    batch_size: int,
    amp_dtype: torch.dtype,
    device: torch.device,
    num_batches: int = 20,
) -> float:
    was_training = model.training
    model.eval()
    losses = []
    for _ in range(num_batches):
        x, y = val_dataset.sample_batch(batch_size, device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y[:, -logits.size(1):].reshape(-1))
        losses.append(loss)

    mean_loss = torch.stack(losses).mean()
    if dist.is_initialized():
        dist.all_reduce(mean_loss, op=dist.ReduceOp.AVG)
    if was_training:
        model.train()
    return mean_loss.item() / math.log(2)