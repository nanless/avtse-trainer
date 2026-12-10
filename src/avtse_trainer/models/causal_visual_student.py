"""Strictly Causal Dual Face (`112x112`) + Lip (`88x88`) 2D-ConvNeXt + Left-Padded TCN Visual Student.

Designed for `CausalAVSubbandStreamNet` (`<= 50 ms` bimodal latency):
  - Zero `BatchNorm` (uses `GroupNorm` for `B=1` streaming determinism).
  - Zero future temporal receptive field: per-frame 2D spatial ConvNeXt stems followed by strictly
    left-padded 1D dilated TCN blocks with explicit ring-buffer state (`forward_step`) so frame-by-frame
    40ms streaming matches full-sequence batch inference to `< 1e-6`.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from avtse_curator.visual.face_lip_bridge import split_face_and_avhubert_lip


class _Spatial2DStem(nn.Module):
    """Per-frame 2D Depthwise-Separable ConvNeXt spatial encoder (`0` temporal receptive field)."""

    def __init__(self, in_ch: int, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=5, stride=2, padding=2, bias=False),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv2d(32, 32, kernel_size=5, stride=2, padding=2, groups=32, bias=False),
            nn.Conv2d(32, 64, kernel_size=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1, groups=64, bias=False),
            nn.Conv2d(64, out_dim, kernel_size=1, bias=False),
            nn.GroupNorm(8, out_dim),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )

    def forward(self, x_btchw: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = x_btchw.shape
        h = self.net(x_btchw.reshape(B * T, C, H, W)).flatten(1)
        return h.reshape(B, T, -1)


class _CausalDilatedTCNBlock(nn.Module):
    """Strictly left-padded 1D depthwise-separable TCN block with exact ring-buffer step execution."""

    def __init__(self, dim: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.05) -> None:
        super().__init__()
        self.dim = int(dim)
        self.pad_left = (int(kernel_size) - 1) * int(dilation)
        self.norm = nn.LayerNorm(dim)
        self.dw = nn.Conv1d(dim, dim, kernel_size=kernel_size, dilation=dilation, groups=dim)
        self.pw = nn.Linear(dim, dim * 2)
        self.drop = nn.Dropout(dropout)

    def forward_batch(self, x_btd: torch.Tensor) -> torch.Tensor:
        h = self.norm(x_btd).transpose(1, 2)  # (B, D, T)
        h_pad = F.pad(h, (self.pad_left, 0))
        c = self.dw(h_pad).transpose(1, 2)
        v, g = self.pw(F.gelu(c)).chunk(2, dim=-1)
        return x_btd + self.drop(v * torch.sigmoid(g))

    def forward_step(self, x_b1d: torch.Tensor, cache_bdl: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x_b1d: (B, 1, D), cache_bdl: (B, D, pad_left)
        h_cur = self.norm(x_b1d).transpose(1, 2)  # (B, D, 1)
        window = torch.cat([cache_bdl, h_cur], dim=-1)  # (B, D, pad_left + 1)
        new_cache = window[:, :, -self.pad_left :] if self.pad_left > 0 else cache_bdl
        c = self.dw(window).transpose(1, 2)  # (B, 1, D)
        v, g = self.pw(F.gelu(c)).chunk(2, dim=-1)
        return x_b1d + self.drop(v * torch.sigmoid(g)), new_cache


class CausalDualFaceLipStudent(nn.Module):
    """Causal Dual `112x112` Full-Face + `88x88` Lip Student supporting batch & 1-frame step modes."""

    def __init__(self, stem_dim: int = 128, fused_dim: int = 192, dropout: float = 0.05) -> None:
        super().__init__()
        self.stem_dim = int(stem_dim)
        self.fused_dim = int(fused_dim)
        self.face_stem = _Spatial2DStem(3, self.stem_dim)
        self.lip_stem = _Spatial2DStem(1, self.stem_dim)
        self.face_proj = nn.Linear(self.stem_dim, self.fused_dim)
        self.lip_proj = nn.Linear(self.stem_dim, self.fused_dim)
        self.alpha_gate = nn.Sequential(nn.Linear(self.fused_dim * 2 + 1, self.fused_dim), nn.Sigmoid())
        self.tcn_blocks = nn.ModuleList(
            [
                _CausalDilatedTCNBlock(self.fused_dim, kernel_size=3, dilation=1, dropout=dropout),
                _CausalDilatedTCNBlock(self.fused_dim, kernel_size=3, dilation=2, dropout=dropout),
            ]
        )
        self.out_norm = nn.LayerNorm(self.fused_dim)
        self.pvad_head = nn.Linear(self.fused_dim + 1, 1)
        self.lip_rel_head = nn.Sequential(nn.Linear(self.fused_dim + 1, 64), nn.GELU(), nn.Linear(64, 1))
        nn.init.constant_(self.lip_rel_head[-1].bias, 2.0)

    def init_caches(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> list[torch.Tensor]:
        return [
            torch.zeros((batch_size, self.fused_dim, blk.pad_left), device=device, dtype=dtype)
            for blk in self.tcn_blocks
        ]

    def _fuse_spatial(
        self, target_video_rgb: torch.Tensor, valid_frames_25hz: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        face_5d, lip_88_5d, vis_prior = split_face_and_avhubert_lip(
            target_video_rgb, valid_frames_25hz=valid_frames_25hz
        )
        face_btchw = face_5d.permute(0, 2, 1, 3, 4).contiguous()
        lip_btchw = lip_88_5d.permute(0, 2, 1, 3, 4).contiguous()
        f_h = F.gelu(self.face_proj(self.face_stem(face_btchw)))
        l_h = F.gelu(self.lip_proj(self.lip_stem(lip_btchw)))
        alpha = self.alpha_gate(torch.cat([l_h, f_h, vis_prior.unsqueeze(-1)], dim=-1))
        spatial = alpha * l_h + (1.0 - alpha) * f_h
        return spatial, alpha.mean(dim=-1), vis_prior, lip_88_5d

    def forward(
        self, target_video_rgb: torch.Tensor, *, valid_frames_25hz: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        h, alpha_mean, vis_prior, lip_88_5d = self._fuse_spatial(target_video_rgb, valid_frames_25hz)
        for blk in self.tcn_blocks:
            h = blk.forward_batch(h)
        fused = self.out_norm(h)
        rel_in = torch.cat([fused, vis_prior.unsqueeze(-1)], dim=-1)
        vis_rel_logits = self.lip_rel_head(rel_in).squeeze(-1)
        c_vis = vis_prior * torch.sigmoid(vis_rel_logits)
        vis_pvad = self.pvad_head(torch.cat([fused, c_vis.unsqueeze(-1)], dim=-1)).squeeze(-1)
        return {
            "visual_feat_25hz": fused,
            "visual_pvad_logits_25hz": vis_pvad,
            "vis_rel_logits_25hz": vis_rel_logits,
            "frame_presence_25hz": vis_prior,
            "lip_gate_alpha_25hz": alpha_mean,
            "vis_prior_25hz": c_vis,
            "lip_88_5d": lip_88_5d,
        }

    def forward_step(
        self, frame_rgb_b1chw: torch.Tensor, caches: list[torch.Tensor]
    ) -> tuple[dict[str, torch.Tensor], list[torch.Tensor]]:
        h, alpha_mean, vis_prior, _ = self._fuse_spatial(frame_rgb_b1chw)
        new_caches: list[torch.Tensor] = []
        for blk, c in zip(self.tcn_blocks, caches):
            h, nc = blk.forward_step(h, c)
            new_caches.append(nc)
        fused = self.out_norm(h)
        vis_rel_logits = self.lip_rel_head(torch.cat([fused, vis_prior.unsqueeze(-1)], dim=-1)).squeeze(-1)
        c_vis = vis_prior * torch.sigmoid(vis_rel_logits)
        vis_pvad = self.pvad_head(torch.cat([fused, c_vis.unsqueeze(-1)], dim=-1)).squeeze(-1)
        return (
            {
                "visual_feat_25hz": fused,
                "visual_pvad_logits_25hz": vis_pvad,
                "vis_rel_logits_25hz": vis_rel_logits,
                "frame_presence_25hz": vis_prior,
                "lip_gate_alpha_25hz": alpha_mean,
                "vis_prior_25hz": c_vis,
            },
            new_caches,
        )
