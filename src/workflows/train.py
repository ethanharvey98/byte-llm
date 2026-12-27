import argparse
import math
from pathlib import Path
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from data.memmap import ByteMemmapDataset
from model.perceiver_ar_byte_gpt import PerceiverARByteGPT, PerceiverARByteConfig
from workflows.ddp import cleanup_ddp, init_ddp
from workflows.eval import evaluate_bpb


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DDP PerceiverARByteGPT pretraining workflow")
    parser.add_argument("--train-bin", type=Path, default=Path("data/shards/fineweb_train.bin"))
    parser.add_argument("--val-bin", type=Path, default=Path("data/shards/fineweb_val.bin"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--block-size", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1337)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ctx = init_ddp()
    try:
        cfg = PerceiverARByteConfig(block_size=args.block_size)
        args.ckpt_dir.mkdir(parents=True, exist_ok=True)

        train_ds = ByteMemmapDataset(str(args.train_bin), cfg.block_size, seed=args.seed + ctx.rank)
        val_ds = ByteMemmapDataset(str(args.val_bin), cfg.block_size, seed=42)

        model = PerceiverARByteGPT(cfg).to(ctx.device)
        if ctx.world_size > 1:
            model = DDP(model, device_ids=[ctx.local_rank])

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
        use_cuda = ctx.device.type == "cuda"
        amp_dtype = torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=(use_cuda and amp_dtype == torch.float16))

        for step in range(1, args.steps + 1):
            x, y = train_ds.sample_batch(args.batch_size, ctx.device)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y[:, -logits.size(1):].reshape(-1))

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            if step % args.log_every == 0 or step == 1:
                avg_loss = loss.detach()
                if dist.is_initialized():
                    dist.all_reduce(avg_loss, op=dist.ReduceOp.AVG)
                if ctx.is_master:
                    print(f"step={step} train_bpb={avg_loss.item() / math.log(2):.4f}")

            if step % args.eval_every == 0:
                val_bpb = evaluate_bpb(model, val_ds, args.batch_size, amp_dtype, ctx.device)
                if ctx.is_master:
                    raw_model = model.module if isinstance(model, DDP) else model
                    ckpt_path = args.ckpt_dir / f"step_{step}.pt"
                    torch.save(
                        {
                            "step": step,
                            "cfg": cfg.__dict__,
                            "model": raw_model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "val_bpb": val_bpb,
                        },
                        ckpt_path,
                    )
                    print(f"[ckpt] step={step} val_bpb={val_bpb:.4f} -> {ckpt_path}")
    finally:
        cleanup_ddp()


if __name__ == "__main__":
    main()