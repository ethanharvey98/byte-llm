from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class PerceiverARByteConfig:
    vocab_size: int = 256
    d_model: int = 512
    n_heads: int = 8
    n_latent_layers: int = 8
    target_len: int = 512
    block_size: int = 4096
    dropout: float = 0.0


def alibi_slopes(n_heads: int) -> torch.Tensor:
    if n_heads <= 0:
        raise ValueError(f"n_heads must be positive, got {n_heads}")
    pow2 = 1 << (n_heads.bit_length() - 1)
    slopes = [2.0 ** (-8.0 * i / pow2) for i in range(1, pow2 + 1)]
    if n_heads != pow2:
        rem = n_heads - pow2
        slopes += [2.0 ** (-4.0 * (2 * i + 1) / (2 * pow2)) for i in range(rem)]
    return torch.tensor(slopes, dtype=torch.float32)


def causal_alibi_mask(
    q_pos: torch.Tensor,
    k_pos: torch.Tensor,
    slopes: torch.Tensor | None,
    dtype: torch.dtype,
) -> torch.Tensor:
    delta = q_pos[:, None] - k_pos[None, :]
    causal = delta >= 0
    penalty = -slopes[:, None, None] * delta.clamp_min(0).float()
    mask = torch.where(causal[None, :, :], penalty, float("-inf"))
    return mask.unsqueeze(0).to(dtype)


class Attention(nn.Module):
    def __init__(self, cfg: PerceiverARByteConfig):
        super().__init__()
        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.dropout = cfg.dropout
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.register_buffer("slopes", alibi_slopes(cfg.n_heads), persistent=False)

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: torch.Tensor,
        q_pos: torch.Tensor,
        k_pos: torch.Tensor,
    ) -> torch.Tensor:
        bsz, q_len, _ = q_in.shape
        k_len = kv_in.shape[1]

        q = self.q_proj(q_in).view(bsz, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv_in).view(bsz, k_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).view(bsz, k_len, self.n_heads, self.head_dim).transpose(1, 2)

        mask = causal_alibi_mask(q_pos, k_pos, self.slopes, q.dtype)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0
        )
        out = out.transpose(1, 2).contiguous().view(bsz, q_len, -1)
        return self.out_proj(out)


class LatentBlock(nn.Module):
    def __init__(self, cfg: PerceiverARByteConfig):
        super().__init__()
        d = cfg.d_model
        self.ln_attn = nn.LayerNorm(d)
        self.self_attn = Attention(cfg)
        self.ln_mlp = nn.LayerNorm(d)
        self.mlp = nn.Sequential(
            nn.Linear(d, 4 * d),
            nn.GELU(),
            nn.Linear(4 * d, d),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        h = self.ln_attn(x)
        x = x + self.self_attn(h, h, pos, pos)
        return x + self.mlp(self.ln_mlp(x))


class PerceiverARByteGPT(nn.Module):
    def __init__(self, cfg: PerceiverARByteConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.tok_emb = nn.Embedding(cfg.vocab_size, d)
        self.ln_kv = nn.LayerNorm(d)
        self.ln_q = nn.LayerNorm(d)
        self.cross_attn = Attention(cfg)
        self.latent_blocks = nn.ModuleList(
            LatentBlock(cfg) for _ in range(cfg.n_latent_layers)
        )
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight

    def forward(self, idx: torch.Tensor, target_len: int | None = None) -> torch.Tensor:
        _, ctx_len = idx.shape
        n_tgt = min(ctx_len, self.cfg.target_len if target_len is None else target_len)

        emb = self.tok_emb(idx)
        kv_in = self.ln_kv(emb)
        q_in = self.ln_q(emb[:, -n_tgt:])

        k_pos = torch.arange(ctx_len, device=idx.device)
        q_pos = k_pos[-n_tgt:]

        latents = self.cross_attn(q_in, kv_in, q_pos, k_pos)
        for block in self.latent_blocks:
            latents = block(latents, q_pos)

        return self.head(self.ln_f(latents))