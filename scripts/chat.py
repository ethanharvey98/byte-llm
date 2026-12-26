import argparse
import dataclasses
import inspect
from pathlib import Path
import torch
import torch.nn.functional as F

from src.data.utf8 import EOS_BYTE
from src.model import byte_gpt as byte_gpt_mod
from src.model.byte_gpt import ByteGPT


def _build_cfg(raw_cfg) -> object:
    cfg_cls = (
        getattr(byte_gpt_mod, "ByteGPTConfig", None)
        or getattr(byte_gpt_mod, "ModelConfig", None)
        or getattr(byte_gpt_mod, "Config", None)
    )
    if cfg_cls is None:
        sig = inspect.signature(ByteGPT.__init__)
        ann = sig.parameters.get("cfg").annotation if "cfg" in sig.parameters else None
        if isinstance(ann, type):
            cfg_cls = ann

    if raw_cfg is None:
        if cfg_cls is None:
            raise RuntimeError("Could not find ByteGPT config class; pass one explicitly.")
        return cfg_cls()

    if isinstance(raw_cfg, dict):
        if cfg_cls is None:
            return raw_cfg
        valid = {f.name for f in dataclasses.fields(cfg_cls)} if dataclasses.is_dataclass(cfg_cls) else None
        kwargs = {k: v for k, v in raw_cfg.items() if valid is None or k in valid}
        return cfg_cls(**kwargs)

    return raw_cfg


def load_model(ckpt_path: Path, device: torch.device) -> ByteGPT:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    if isinstance(ckpt, dict):
        state = (
            ckpt.get("model")
            or ckpt.get("model_state_dict")
            or ckpt.get("state_dict")
            or ckpt
        )
        raw_cfg = ckpt.get("cfg") or ckpt.get("model_cfg") or ckpt.get("config")
    else:
        state = ckpt
        raw_cfg = None

    if isinstance(state, dict):
        state = {k.removeprefix("module."): v for k, v in state.items()}

    cfg = _build_cfg(raw_cfg)
    model = ByteGPT(cfg)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        print(f"[warn] load_state_dict missing={missing} unexpected={unexpected}")
    model.to(device)
    model.eval()
    return model


@torch.inference_mode()
def generate_bytes(
    model: ByteGPT,
    prompt_bytes: bytes,
    max_new_bytes: int,
    temperature: float,
    top_k: int,
    block_size: int,
    device: torch.device,
) -> bytes:
    tokens = list(prompt_bytes)
    out = []

    for _ in range(max_new_bytes):
        ctx = torch.tensor(tokens[-block_size:], dtype=torch.long, device=device).unsqueeze(0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(ctx)
            if isinstance(logits, tuple):
                logits = logits[0]
            next_logits = logits[:, -1, :].float()

        if temperature <= 0:
            next_byte = int(torch.argmax(next_logits, dim=-1).item())
        else:
            probs = F.softmax(next_logits / temperature, dim=-1)
            if top_k > 0:
                vals, idx = torch.topk(probs, k=min(top_k, probs.size(-1)))
                probs = torch.zeros_like(probs).scatter_(-1, idx, vals)
                probs = probs / probs.sum(dim=-1, keepdim=True)
            next_byte = int(torch.multinomial(probs, num_samples=1).item())

        tokens.append(next_byte)
        out.append(next_byte)
        if next_byte == EOS_BYTE:
            break

    return bytes(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, default=Path("checkpoints/step_2000.pt"))
    parser.add_argument("--max-bytes", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--block-size", type=int, default=512)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.ckpt, device)

    print(f"Loaded {args.ckpt} on {device}. Type 'exit' or Ctrl+C to quit.")
    while True:
        try:
            user_text = input("\nYou> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if user_text.strip().lower() in {"exit", "quit"}:
            break

        prompt = user_text.encode("utf-8")
        reply_bytes = generate_bytes(
            model=model,
            prompt_bytes=prompt,
            max_new_bytes=args.max_bytes,
            temperature=args.temperature,
            top_k=args.top_k,
            block_size=args.block_size,
            device=device,
        )
        print("Bot> " + reply_bytes.decode("utf-8", errors="replace"))


if __name__ == "__main__":
    main()