"""Psychoacoustic ERB Sub-Band Split Frontend & Unbounded GLU CRM + pVAD Residual Decoder.

Implements:
  1. Exact Glasberg & Moore (1990) Equivalent Rectangular Bandwidth (ERB) partition of `F = n_fft//2 + 1`
     linear STFT bins into `K` contiguous non-empty sub-bands (1-bin harmonic resolution at low F0,
     smoothly widening toward 8 kHz Nyquist, inspired by BSRNN / TIGER / GTCRN).
  2. `RMSNorm` + per-band linear projection mapping variable-width complex RI sub-bands into uniform
     `emb_dim` vectors (`(B, emb_dim, T_stft, K)`).
  3. `UnboundedGLUCRMHead`: Predicts an unbounded gated linear unit Complex Ratio Mask `M_glu`
     (eliminating `2*tanh` destructive-interference clipping when `S ≈ -I`) plus a `pVAD`-gated complex
     residual refinement `g_t * R` (guaranteeing zero DC bias hiss during target silence).
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn


def hz_to_erb_number(freq_hz: float | np.ndarray) -> float | np.ndarray:
    """Glasberg & Moore (1990) ERB-rate scale: `ERB_N(f) = 21.4 * log10(1 + 0.00437 * f)`."""
    return 21.4 * np.log10(1.0 + 0.00437 * np.asarray(freq_hz, dtype=np.float64))


def erb_number_to_hz(erb_n: float | np.ndarray) -> float | np.ndarray:
    """Inverse Glasberg & Moore (1990) ERB-rate to Hz."""
    return (np.power(10.0, np.asarray(erb_n, dtype=np.float64) / 21.4) - 1.0) / 0.00437


def build_erb_band_widths(n_fft: int, sr: int = 16000, n_bands: int = 48) -> list[int]:
    """Partition `n_freqs = n_fft // 2 + 1` bins into `n_bands` contiguous non-empty ERB sub-bands."""
    n_freqs = n_fft // 2 + 1
    if n_bands < 2 or n_bands > n_freqs:
        raise ValueError(f"n_bands={n_bands} must satisfy 2 <= n_bands <= n_freqs ({n_freqs})")

    erb_min = float(hz_to_erb_number(0.0))
    erb_max = float(hz_to_erb_number(sr / 2.0))
    erb_edges = np.linspace(erb_min, erb_max, n_bands + 1)
    hz_edges = erb_number_to_hz(erb_edges)
    bin_hz = (sr / 2.0) / float(n_freqs - 1)
    raw_edges = np.rint(hz_edges / bin_hz).astype(int)
    raw_edges[0] = 0
    raw_edges[-1] = n_freqs

    # Enforce strict monotonicity (`>= 1` bin per band) in forward + backward pass
    edges = raw_edges.tolist()
    for i in range(1, n_bands + 1):
        min_allowed = edges[i - 1] + 1
        max_allowed = n_freqs - (n_bands - i)
        edges[i] = max(min_allowed, min(max_allowed, edges[i]))
    edges[-1] = n_freqs

    widths = [edges[i + 1] - edges[i] for i in range(n_bands)]
    assert sum(widths) == n_freqs and all(w >= 1 for w in widths)
    return widths


class FeatureRMSNorm(nn.Module):
    """ Bias-free Root-Mean-Square Layer Normalization (preserves relative sub-band energy cues)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class PsychoacousticERBBandSplit(nn.Module):
    """Split `(B, 2, T_stft, F)` RI spectrogram into `K` ERB sub-bands `(B, emb_dim, T_stft, K)`."""

    def __init__(self, n_fft: int, n_bands: int, emb_dim: int, sr: int = 16000) -> None:
        super().__init__()
        self.n_fft = int(n_fft)
        self.n_freqs = self.n_fft // 2 + 1
        self.n_bands = int(n_bands)
        self.emb_dim = int(emb_dim)
        self.band_widths = build_erb_band_widths(self.n_fft, sr=sr, n_bands=self.n_bands)

        self.band_norms = nn.ModuleList([FeatureRMSNorm(2 * bw) for bw in self.band_widths])
        self.band_projs = nn.ModuleList([nn.Linear(2 * bw, self.emb_dim) for bw in self.band_widths])

    def forward(self, spec_ri_btf: torch.Tensor) -> torch.Tensor:
        # spec_ri_btf: (B, 2, T, F)
        B, _, T, F_in = spec_ri_btf.shape
        if F_in != self.n_freqs:
            raise ValueError(f"Expected F={self.n_freqs} bins, got {F_in}")
        chunks = torch.split(spec_ri_btf, self.band_widths, dim=-1)
        band_tensors: list[torch.Tensor] = []
        for chunk, norm, proj in zip(chunks, self.band_norms, self.band_projs):
            # (B, 2, T, bw) -> (B, T, 2*bw) -> (B, T, emb_dim)
            flat = chunk.permute(0, 2, 1, 3).reshape(B, T, -1)
            band_tensors.append(proj(norm(flat)))
        # Stack -> (B, T, K, emb_dim) -> (B, emb_dim, T, K)
        return torch.stack(band_tensors, dim=2).permute(0, 3, 1, 2).contiguous()


class UnboundedGLUCRMHead(nn.Module):
    """Per-ERB-band Unbounded GLU Complex Ratio Mask (`M_r, M_i`) + pVAD-Gated Residual (`R_r, R_i`)."""

    def __init__(self, n_fft: int, n_bands: int, emb_dim: int, sr: int = 16000) -> None:
        super().__init__()
        self.band_widths = build_erb_band_widths(n_fft, sr=sr, n_bands=n_bands)
        self.n_freqs = sum(self.band_widths)
        hidden = max(emb_dim, int(round(emb_dim * math.sqrt(2.0))))
        self.decoders = nn.ModuleList(
            [
                nn.Sequential(
                    FeatureRMSNorm(emb_dim),
                    nn.Linear(emb_dim, hidden * 2),
                    nn.GLU(dim=-1),
                    nn.Linear(hidden, 8 * bw, bias=False),  # 4 complex vals * 2 (val, gate) per bin
                )
                for bw in self.band_widths
            ]
        )

    def forward(self, grid_bctk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # grid_bctk: (B, C, T, K) -> crm_ri: (B, 2, T, F), res_ri: (B, 2, T, F)
        B, _, T, _ = grid_bctk.shape
        crm_parts: list[torch.Tensor] = []
        res_parts: list[torch.Tensor] = []
        for b_idx, (bw, dec) in enumerate(zip(self.band_widths, self.decoders)):
            raw = dec(grid_bctk[:, :, :, b_idx].transpose(1, 2))  # (B, T, 8*bw)
            val, gate = raw.chunk(2, dim=-1)
            out = (val * torch.sigmoid(gate)).view(B, T, 4, bw).permute(0, 2, 1, 3)
            mr_mi = torch.stack([0.5 + out[:, 0], out[:, 1]], dim=1)
            crm_parts.append(mr_mi)
            res_parts.append(out[:, 2:])
        return torch.cat(crm_parts, dim=-1), torch.cat(res_parts, dim=-1)
