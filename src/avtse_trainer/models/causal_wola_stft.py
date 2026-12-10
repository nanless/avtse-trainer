"""Exact Zero-Lookahead Causal WOLA STFT/iSTFT (`20ms` window, `10ms` hop, `10.0ms` WOLA delay).

Uses strictly positive half-sine `sqrt(Hann)` window `w[n] = sin(pi * (n + 0.5) / W)` satisfying
exact 2nd-order WOLA unity `w^2[n] + w^2[n + H] == 1.0` for all `n in [0, H - 1]`.
"""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


class CausalWOLASTFT(nn.Module):
    """Causal Weighted Overlap-Add STFT supporting vectorized batch and 40ms (`4`-hop) step modes."""

    def __init__(self, n_fft: int = 320, hop_length: int = 160) -> None:
        super().__init__()
        if n_fft != 2 * hop_length:
            raise ValueError(f"Exact 2nd-order half-sine WOLA requires n_fft == 2 * hop_length, got {n_fft}, {hop_length}")
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.n_freqs = self.n_fft // 2 + 1
        n = torch.arange(self.n_fft, dtype=torch.float32)
        win = torch.sin(math.pi * (n + 0.5) / float(self.n_fft))
        self.register_buffer("window", win, persistent=False)

    def init_caches(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        ana = torch.zeros((batch_size, self.hop_length), device=device, dtype=torch.float32)
        syn = torch.zeros((batch_size, self.hop_length), device=device, dtype=torch.float32)
        return ana, syn

    def analyze_batch(self, wav_bn: torch.Tensor) -> torch.Tensor:
        """Causal STFT `(B, N) -> complex (B, T_hops = N // H, F)` with `0` future samples."""
        w = self.window.to(device=wav_bn.device, dtype=torch.float32)
        padded = F.pad(wav_bn.float(), (self.hop_length, 0))
        frames = padded.unfold(dimension=-1, size=self.n_fft, step=self.hop_length)
        return torch.fft.rfft(frames * w, n=self.n_fft, dim=-1)

    def analyze_step(self, chunk_b640: torch.Tensor, ana_cache: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Analyze one `40ms` (`640`-sample = `4`-hop) audio chunk using `160`-sample history cache."""
        w = self.window.to(device=chunk_b640.device, dtype=torch.float32)
        c32 = chunk_b640.float()
        buf = torch.cat([ana_cache, c32], dim=-1)
        new_cache = buf[:, -self.hop_length :].contiguous()
        frames = buf.unfold(dimension=-1, size=self.n_fft, step=self.hop_length)  # (B, 4, 320)
        return torch.fft.rfft(frames * w, n=self.n_fft, dim=-1), new_cache

    def synthesize_batch(self, spec_btf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Vectorized WOLA synthesis returning `(est_aligned_bn, est_streaming_delayed_bn)`."""
        B, T_hops, _ = spec_btf.shape
        H = self.hop_length
        w = self.window.to(device=spec_btf.device, dtype=torch.float32)
        y = torch.fft.irfft(spec_btf, n=self.n_fft, dim=-1) * w  # (B, T_hops, 2*H)

        first_half = y[:, :, :H]   # (B, T_hops, H)
        second_half = y[:, :, H:]  # (B, T_hops, H)
        z = torch.zeros((B, 1, H), device=y.device, dtype=y.dtype)
        full_ola = torch.cat([first_half, z], dim=1) + torch.cat([z, second_half], dim=1)  # (B, T_hops + 1, H)
        flat = full_ola.reshape(B, (T_hops + 1) * H)
        n_samples = T_hops * H
        est_streaming = flat[:, :n_samples]
        est_aligned = flat[:, H : H + n_samples]
        return est_aligned, est_streaming

    def synthesize_step(self, spec_b4f: torch.Tensor, syn_cache: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Synthesize `640` real-time streaming samples from `4` causal hops + `160`-sample WOLA tail."""
        H = self.hop_length
        w = self.window.to(device=spec_b4f.device, dtype=torch.float32)
        y = torch.fft.irfft(spec_b4f, n=self.n_fft, dim=-1) * w  # (B, 4, 2*H)
        outs: list[torch.Tensor] = []
        cur_syn = syn_cache
        for j in range(y.shape[1]):
            outs.append(cur_syn + y[:, j, :H])
            cur_syn = y[:, j, H:].contiguous()
        return torch.cat(outs, dim=-1), cur_syn
