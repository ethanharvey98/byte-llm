# byte-llm

## Installing Environment

```bash
uv venv .venv
source .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
uv pip install -e .
```

## Chatting

```
srun --pty -p gpu --constraint="a100-40G" --gres=gpu:a100:1 --cpus-per-task=4 --mem=32G --time=01:00:00 bash
source .venv/bin/activate
PYTHONPATH=. python scripts/chat.py --ckpt checkpoints/step_2000.pt --temperature 0.7
Loaded checkpoints/step_2000.pt on cuda. Type 'exit' or Ctrl+C to quit.

You> Hello, Bot!
Bot> Hello!
```
