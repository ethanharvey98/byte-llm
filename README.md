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
source .venv/bin/activate
PYTHONPATH=. python scripts/chat.py --ckpt checkpoints/step_30000.pt --temperature 0.7
Loaded checkpoints/step_10000.pt on cuda. Type 'exit' or Ctrl+C to quit.

User> Hello, LLM!
LLM> Hello!
```
