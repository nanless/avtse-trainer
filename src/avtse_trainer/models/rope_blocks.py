"""1D Rotary Positional Embeddings (RoPE), Macaron ConvSwiGLU & Tri-Path Locoformer Grid Blocks."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from avtse_trainer.models.erb_bandsplit import FeatureRMSNorm


def _apply_rope_1d(q: torch.Tensor, k: torch.Tensor, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    # q, k: (B, H, L, D_h) with even D_h
    L, Dh = q.shape[-2], q.shape[-1]
    half = Dh // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=q.device, dtype=torch.float32) / float(half)))
    pos = torch.arange(L, device=q.device, dtype=torch.float32)
    angles = torch.outer(pos, inv_freq)  # (L, half)
    cos = torch.cos(angles).to(dtype=q.dtype).view(1, 1, L, half)
    sin = torch.sin(angles).to(dtype=q.dtype).view(1, 1, L, half)

    def _rot(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., :half], x[..., half : 2 * half]
        rx = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
        return rx if 2 * half == Dh else torch.cat([rx, x[..., 2 * half :]], dim=-1)

    return _rot(q), _rot(k)


class RoPEMultiHeadSelfAttention(nn.Module):
    """Multi-Head Self-Attention with 1D Rotary Positional Embeddings (`TF-Locoformer` / `BS-RoFormer`)."""

    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.05) -> None:
        super().__init__()
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.norm = FeatureRMSNorm(self.dim)
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=False)
        self.proj = nn.Linear(self.dim, self.dim)
        self.dropout = float(dropout)

    def forward(self, x_bld: torch.Tensor) -> torch.Tensor:
        B, L, D = x_bld.shape
        q, k, v = self.qkv(self.norm(x_bld)).chunk(3, dim=-1)
        q = q.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        q, k = _apply_rope_1d(q, k)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        return self.proj(out.transpose(1, 2).reshape(B, L, D))


class ConvSwiGLU(nn.Module):
    """Depthwise-1D Convolutional SwiGLU FFN (`TF-Locoformer`, Saijo et al. 2024)."""

    def __init__(self, dim: int, mult: int = 2, kernel_size: int = 5, dropout: float = 0.05) -> None:
        super().__init__()
        hidden = int(dim * mult)
        self.norm = FeatureRMSNorm(dim)
        self.in_proj = nn.Linear(dim, hidden * 2)
        self.dw = nn.Conv1d(hidden * 2, hidden * 2, kernel_size=kernel_size, padding=kernel_size // 2, groups=hidden * 2)
        self.out_proj = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x_bld: torch.Tensor) -> torch.Tensor:
        h = self.dw(self.in_proj(self.norm(x_bld)).transpose(1, 2)).transpose(1, 2)
        u, v = h.chunk(2, dim=-1)
        return self.drop(self.out_proj(F.silu(u) * v))


class TriPathRoPELocoformerBlock(nn.Module):
    """Tri-Path Offline SOTA Grid Block:
      1. Intra-Frame ERB-Band BiGRU + RoPE-MHSA + ConvSwiGLU
      2. Inter-Frame Macaron ConvSwiGLU -> Temporal RoPE-MHSA -> ConvSwiGLU
      3. Cross-Modal Visual Gated FiLM Conditioning (`100Hz`)
    """

    def __init__(self, emb_dim: int, hidden_dim: int, vis_dim: int, attn_heads: int = 4, dropout: float = 0.08) -> None:
        super().__init__()
        self.band_norm = FeatureRMSNorm(emb_dim)
        self.band_gru = nn.GRU(emb_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.band_proj = nn.Linear(hidden_dim * 2, emb_dim)
        self.band_attn = RoPEMultiHeadSelfAttention(emb_dim, num_heads=attn_heads, dropout=dropout)
        self.band_ffn = ConvSwiGLU(emb_dim, mult=2, kernel_size=3, dropout=dropout)

        self.time_ffn1 = ConvSwiGLU(emb_dim, mult=2, kernel_size=5, dropout=dropout)
        self.time_attn = RoPEMultiHeadSelfAttention(emb_dim, num_heads=attn_heads, dropout=dropout)
        self.time_ffn2 = ConvSwiGLU(emb_dim, mult=2, kernel_size=5, dropout=dropout)

        self.vis_film = nn.Linear(vis_dim, emb_dim * 3)

    def forward(self, x_bctk: torch.Tensor, vis_100hz: torch.Tensor) -> torch.Tensor:
        # x_bctk: (B, C, T, K), vis_100hz: (B, T, D_vis)
        B, C, T, K = x_bctk.shape
        fb = x_bctk.permute(0, 2, 3, 1).reshape(B * T, K, C)
        g_out, _ = self.band_gru(self.band_norm(fb))
        fb = fb + self.band_proj(g_out)
        fb = fb + self.band_attn(fb)
        fb = fb + self.band_ffn(fb)

        tb = fb.view(B, T, K, C).permute(0, 2, 1, 3).reshape(B * K, T, C)
        tb = tb + 0.5 * self.time_ffn1(tb)
        tb = tb + self.time_attn(tb)
        tb = tb + 0.5 * self.time_ffn2(tb)
        out = tb.view(B, K, T, C).permute(0, 3, 2, 1).contiguous()

        gamma, beta, gate = self.vis_film(vis_100hz).chunk(3, dim=-1)
        mod = (1.0 + 0.5 * torch.tanh(gamma.transpose(1, 2).unsqueeze(-1))) * out + beta.transpose(1, 2).unsqueeze(-1)
        return out + torch.sigmoid(gate.transpose(1, 2).unsqueeze(-1)) * (mod - out)
