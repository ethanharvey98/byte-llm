import argparse
import dataclasses
import inspect
from pathlib import Path
import torch
import torch.nn.functional as F

from src.data.utf8 import EOS_BYTE
from src.model import perceiver_ar_byte_gpt
from src.model.perceiver_ar_byte_gpt import PerceiverARByteGPT, PerceiverARByteConfig

USER_PREFIX = b"User: "
BOT_PREFIX = b"LLM: "
TURN_SEP = b"\n"
STOP_SEQUENCES = (b"\nUser:", b"\nLLM:")

def _build_cfg(raw_cfg) -> PerceiverARByteConfig:
    cfg_cls = (
        getattr(perceiver_ar_byte_gpt, "PerceiverARByteConfig", None)
    )
    if cfg_cls is None:
        sig = inspect.signature(PerceiverARByteGPT.__init__)
        ann = sig.parameters.get("cfg").annotation if "cfg" in sig.parameters else None
        cfg_cls = ann if isinstance(ann, type) else PerceiverARByteConfig

    if raw_cfg is None:
        return cfg_cls()

    if isinstance(raw_cfg, dict):
        valid = {f.name for f in dataclasses.fields(cfg_cls)} if dataclasses.is_dataclass(cfg_cls) else None
        kwargs = {k: v for k, v in raw_cfg.items() if valid is None or k in valid}
        return cfg_cls(**kwargs)

    return raw_cfg


def load_model(ckpt_path: Path, device: torch.device) -> PerceiverARByteGPT:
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
    model = PerceiverARByteGPT(cfg)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        print(f"[warn] load_state_dict missing={missing} unexpected={unexpected}")
    model.to(device)
    model.eval()
    return model


def _pad_to_patch(tokens: list[int], patch_size: int, pad_byte: int = 0) -> list[int]:
    if patch_size <= 1:
        return tokens
    rem = len(tokens) % patch_size
    if rem == 0:
        return tokens
    return ([pad_byte] * (patch_size - rem)) + tokens


def _slice_history(history: bytearray, block_size: int, patch_size: int) -> list[int]:
    if block_size <= 0:
        return list(history)
    window = bytes(history[-block_size:])
    if patch_size > 1 and len(window) > patch_size:
        nl = window.find(b"\n")
        if 0 < nl < len(window) // 2:
            window = window[nl + 1 :]
    return list(window)


def _strip_stop_sequence(out_bytes: bytes) -> bytes:
    earliest = len(out_bytes)
    for seq in STOP_SEQUENCES:
        idx = out_bytes.find(seq)
        if idx != -1 and idx < earliest:
            earliest = idx
    return out_bytes[:earliest]


@torch.inference_mode()
def generate_bytes(
    model: PerceiverARByteGPT,
    prompt_bytes: bytes,
    max_new_bytes: int,
    temperature: float,
    top_k: int,
    block_size: int,
    device: torch.device,
) -> bytes:
    patch_size = max(1, int(getattr(getattr(model, "cfg", None), "patch_size", 1)))
    vocab_size = getattr(getattr(model, "cfg", None), "vocab_size", None)
    eos_in_vocab = isinstance(EOS_BYTE, int) and (vocab_size is None or 0 <= EOS_BYTE < vocab_size)

    tokens = list(prompt_bytes)
    out: list[int] = []

    for _ in range(max_new_bytes):
        window = tokens[-block_size:]
        if not window:
            window = [0]
        window = _pad_to_patch(window, patch_size)
        ctx = torch.tensor(window, dtype=torch.long, device=device).unsqueeze(0)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(ctx)
            if isinstance(logits, tuple):
                logits = logits[0]
            next_logits = logits[:, -1, :].float()

        if temperature <= 0:
            next_byte = int(torch.argmax(next_logits, dim=-1).item())
        else:
            scaled_logits = next_logits / temperature
            if top_k > 0:
                k = min(top_k, scaled_logits.size(-1))
                kth_vals = torch.topk(scaled_logits, k=k, dim=-1).values[..., -1, None]
                scaled_logits = scaled_logits.masked_fill(scaled_logits < kth_vals, float("-inf"))
            probs = F.softmax(scaled_logits, dim=-1)
            next_byte = int(torch.multinomial(probs, num_samples=1).item())

        if eos_in_vocab and next_byte == EOS_BYTE:
            break

        tokens.append(next_byte)
        out.append(next_byte)

        out_bytes = bytes(out)
        if any(out_bytes.endswith(seq) for seq in STOP_SEQUENCES):
            out_bytes = _strip_stop_sequence(out_bytes)
            return out_bytes

    return _strip_stop_sequence(bytes(out))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, default=Path("checkpoints/step_10000.pt"))
    parser.add_argument("--max-bytes", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--block-size", type=int, default=None)
    parser.add_argument("--system", type=str, default="")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.ckpt, device)
    block_size = args.block_size or getattr(getattr(model, "cfg", None), "block_size", 2048)
    patch_size = max(1, int(getattr(getattr(model, "cfg", None), "patch_size", 1)))

    history = bytearray()
    if args.system.strip():
        history.extend(b"System: " + args.system.strip().encode("utf-8") + TURN_SEP)

    print(f"Loaded {args.ckpt} on {device}. Type 'exit', 'reset', or Ctrl+C to quit.")
    while True:
        try:
            user_text = input("\nUser> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break

        cmd = user_text.strip().lower()
        if cmd in {"exit", "quit"}:
            break
        if cmd in {"reset", "clear"}:
            history.clear()
            if args.system.strip():
                history.extend(b"System: " + args.system.strip().encode("utf-8") + TURN_SEP)
            print("[history cleared]")
            continue

        user_turn = USER_PREFIX + user_text.encode("utf-8") + TURN_SEP + BOT_PREFIX
        history.extend(user_turn)

        prompt_bytes = bytes(_slice_history(history, block_size, patch_size))
        reply_bytes = generate_bytes(
            model=model,
            prompt_bytes=prompt_bytes,
            max_new_bytes=args.max_bytes,
            temperature=args.temperature,
            top_k=args.top_k,
            block_size=block_size,
            device=device,
        )

        reply_text = reply_bytes.decode("utf-8", errors="replace").strip()
        print("LLM> " + reply_text)

        history.extend(reply_bytes.strip() + TURN_SEP)


if __name__ == "__main__":
    main()