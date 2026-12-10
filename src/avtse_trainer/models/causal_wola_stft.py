"""Exact Zero-Lookahead Causal WOLA STFT/iSTFT (`20ms` window, `10ms` hop, `10.0ms` WOLA delay).

Supports both native `torch.fft.rfft/irfft` and `use_onnx_real_dft=True` pure real-valued float32
orthogonal DFT matrix execution (`0` Complex64 tensors / `0` DFT ops / `0` Unfold ops in ONNX opset 17).
"""
from __future__ import annotations

import math

import torch
from torch import nn


class RealDFTMatrix(nn.Module):
    """Exact float32 real-valued match to `torch.fft.rfft` / `irfft` constructed from float64 bases."""

    def __init__(self, n_fft: int = 320) -> None:
        super().__init__()
        self.n_fft = int(n_fft)
        self.n_freqs = self.n_fft // 2 + 1
        n = torch.arange(self.n_fft, dtype=torch.float64)
        k = torch.arange(self.n_freqs, dtype=torch.float64)
        theta = 2.0 * math.pi * torch.outer(n, k) / float(self.n_fft)
        sc = torch.full((self.n_freqs,), 2.0 / float(self.n_fft), dtype=torch.float64)
        sc[0] = sc[-1] = 1.0 / float(self.n_fft)
        m_re = (torch.cos(theta) * sc.unsqueeze(0)).T.contiguous().to(torch.float32)
        m_im = (-torch.sin(theta) * sc.unsqueeze(0)).T.contiguous().to(torch.float32)
        m_im[0, :] = m_im[-1, :] = 0.0
        self.register_buffer("w_cos", torch.cos(theta).to(torch.float32), persistent=False)
        self.register_buffer("w_sin", (-torch.sin(theta)).to(torch.float32), persistent=False)
        self.register_buffer("m_re", m_re, persistent=False)
        self.register_buffer("m_im", m_im, persistent=False)

    def rfft_ri(self, frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.matmul(frames, self.w_cos), torch.matmul(frames, self.w_sin)

    def irfft_ri(self, spec_re: torch.Tensor, spec_im: torch.Tensor) -> torch.Tensor:
        return torch.matmul(spec_re, self.m_re) + torch.matmul(spec_im, self.m_im)


class CausalWOLASTFT(nn.Module):
    """Causal Weighted Overlap-Add STFT supporting vectorized batch, 40ms step & real-DFT ONNX modes."""

    def __init__(self, n_fft: int = 320, hop_length: int = 160) -> None:
        super().__init__()
        if n_fft != 2 * hop_length:
            raise ValueError(f"Exact 2nd-order half-sine WOLA requires n_fft == 2 * hop_length, got {n_fft}, {hop_length}")
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.n_freqs = self.n_fft // 2 + 1
        self.use_onnx_real_dft: bool = False
        n = torch.arange(self.n_fft, dtype=torch.float32)
        self.register_buffer("window", torch.sin(math.pi * (n + 0.5) / float(self.n_fft)), persistent=False)
        self.real_dft = RealDFTMatrix(self.n_fft)

    def init_caches(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        ana = torch.zeros((batch_size, self.hop_length), device=device, dtype=torch.float32)
        syn = torch.zeros((batch_size, self.hop_length), device=device, dtype=torch.float32)
        return ana, syn

    def _frame_50pct_overlap(self, buf_bn: torch.Tensor) -> torch.Tensor:
        """Frame `(B, (T_hops + 1) * H)` buffer into `(B, T_hops, 2 * H)` using ONNX-safe Reshape + Slice."""
        B = buf_bn.shape[0]
        H = self.hop_length
        rem = int(buf_bn.shape[-1]) % H if not torch.jit.is_tracing() else 0
        if rem != 0:
            buf_bn = buf_bn[:, : buf_bn.shape[-1] - rem]
        hops = buf_bn.reshape(B, -1, H)
        return torch.cat([hops[:, :-1, :], hops[:, 1:, :]], dim=-1)

    def analyze_batch_ri(self, wav_bn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B = wav_bn.shape[0]
        H = self.hop_length
        w = self.window.to(device=wav_bn.device, dtype=torch.float32).view(1, 1, self.n_fft)
        z = torch.zeros((B, H), device=wav_bn.device, dtype=torch.float32)
        buf = torch.cat([z, wav_bn.float()], dim=-1)
        frames = self._frame_50pct_overlap(buf) * w
        if self.use_onnx_real_dft:
            return self.real_dft.rfft_ri(frames)
        sp = torch.fft.rfft(frames, n=self.n_fft, dim=-1)
        return sp.real, sp.imag

    def analyze_batch(self, wav_bn: torch.Tensor) -> torch.Tensor:
        re, im = self.analyze_batch_ri(wav_bn)
        return torch.complex(re, im)

    def analyze_step_ri(self, chunk_b640: torch.Tensor, ana_cache: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = chunk_b640.shape[0]
        H = self.hop_length
        w = self.window.to(device=chunk_b640.device, dtype=torch.float32).view(1, 1, self.n_fft)
        buf = torch.cat([ana_cache.float(), chunk_b640.float()], dim=-1)
        new_cache = buf[:, -H:].contiguous()
        hops = buf.reshape(B, 5, H)
        frames = torch.cat([hops[:, :4, :], hops[:, 1:5, :]], dim=-1) * w
        if self.use_onnx_real_dft:
            re, im = self.real_dft.rfft_ri(frames)
            return re, im, new_cache
        sp = torch.fft.rfft(frames, n=self.n_fft, dim=-1)
        return sp.real, sp.imag, new_cache

    def analyze_step(self, chunk_b640: torch.Tensor, ana_cache: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        re, im, nc = self.analyze_step_ri(chunk_b640, ana_cache)
        return torch.complex(re, im), nc

    def synthesize_batch_ri(self, spec_re: torch.Tensor, spec_im: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T_hops, _ = spec_re.shape
        H = self.hop_length
        w = self.window.to(device=spec_re.device, dtype=torch.float32).view(1, 1, self.n_fft)
        y = (self.real_dft.irfft_ri(spec_re, spec_im) if self.use_onnx_real_dft else torch.fft.irfft(torch.complex(spec_re, spec_im), n=self.n_fft, dim=-1)) * w
        z = torch.zeros((B, 1, H), device=y.device, dtype=y.dtype)
        flat = (torch.cat([y[:, :, :H], z], dim=1) + torch.cat([z, y[:, :, H:]], dim=1)).reshape(B, (T_hops + 1) * H)
        n_s = T_hops * H
        return flat[:, H : H + n_s], flat[:, :n_s]

    def synthesize_batch(self, spec_btf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.synthesize_batch_ri(spec_btf.real, spec_btf.imag)

    def synthesize_step_ri(self, spec_re: torch.Tensor, spec_im: torch.Tensor, syn_cache: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        H = self.hop_length
        w = self.window.to(device=spec_re.device, dtype=torch.float32).view(1, 1, self.n_fft)
        y = (self.real_dft.irfft_ri(spec_re, spec_im) if self.use_onnx_real_dft else torch.fft.irfft(torch.complex(spec_re, spec_im), n=self.n_fft, dim=-1)) * w
        outs: list[torch.Tensor] = []
        cur = syn_cache
        for j in range(y.shape[1]):
            outs.append(cur + y[:, j, :H])
            cur = y[:, j, H:].contiguous()
        return torch.cat(outs, dim=-1), cur

    def synthesize_step(self, spec_b4f: torch.Tensor, syn_cache: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.synthesize_step_ri(spec_b4f.real, spec_b4f.imag, syn_cache)
