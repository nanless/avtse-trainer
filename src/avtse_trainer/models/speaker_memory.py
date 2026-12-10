"""Anti-Drift Tri-Gated Speaker Memory Banks for Offline Large & Causal Streaming AV-TSE.

Prevents `EvoTSE` (2026) speaker memory poisoning during target silence, lip occlusion, or
high-energy interferer bursts via three orthogonal admission gates:
  1. Multimodal `pVAD > open_pvad` (`0.65`)
  2. Mouth visibility `vis_prior > min_vis` (`0.35`)
  3. Cosine similarity against verified anchor `cos(e_t, m_anchor) > min_cos` (`0.30`)
plus `50%` initial-anchor residual pinning (`0.5 * m_init + 0.5 * m_ema`) in streaming mode.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class BidirectionalVerifiedSpeakerMemory(nn.Module):
    """Offline Global Confidence-Weighted + Cosine-Verified Speaker Prototype Memory (`Large`)."""

    def __init__(
        self,
        mem_dim: int = 128,
        open_pvad: float = 0.65,
        min_vis: float = 0.40,
        min_cos: float = 0.35,
    ) -> None:
        super().__init__()
        self.mem_dim = int(mem_dim)
        self.open_pvad = float(open_pvad)
        self.min_vis = float(min_vis)
        self.min_cos = float(min_cos)
        self.proj_in = nn.Linear(self.mem_dim, self.mem_dim)
        self.proj_mod = nn.Linear(self.mem_dim * 2, self.mem_dim)

    def forward(
        self,
        aud_desc_25hz: torch.Tensor,
        pvad_prob_25hz: torch.Tensor,
        vis_prior_25hz: torch.Tensor,
        *,
        initial_memory: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, D = aud_desc_25hz.shape
        e = F.normalize(self.proj_in(aud_desc_25hz), dim=-1, eps=1e-6)
        gate_mask = (pvad_prob_25hz >= self.open_pvad) & (vis_prior_25hz >= self.min_vis)
        conf = (pvad_prob_25hz * vis_prior_25hz) * gate_mask.to(aud_desc_25hz.dtype)
        denom = conf.sum(dim=1, keepdim=True)  # (B, 1)

        raw_proto = (e * conf.unsqueeze(-1)).sum(dim=1) / denom.clamp_min(1e-6)
        has_valid = (denom.squeeze(-1) > 1e-5)
        if initial_memory is not None:
            init_n = F.normalize(initial_memory, dim=-1, eps=1e-6)
            proto = torch.where(has_valid.unsqueeze(-1), F.normalize(0.5 * init_n + 0.5 * raw_proto, dim=-1, eps=1e-6), init_n)
        else:
            fallback = F.normalize(e.mean(dim=1), dim=-1, eps=1e-6)
            proto = torch.where(has_valid.unsqueeze(-1), F.normalize(raw_proto, dim=-1, eps=1e-6), fallback)

        # Second-pass EvoTSE cosine verification against prototype
        cos_aff = (e * proto.unsqueeze(1)).sum(dim=-1)
        verified_w = conf * (cos_aff >= self.min_cos).to(e.dtype)
        v_denom = verified_w.sum(dim=1, keepdim=True)
        refined = (e * verified_w.unsqueeze(-1)).sum(dim=1) / v_denom.clamp_min(1e-6)
        proto = torch.where((v_denom.squeeze(-1) > 1e-5).unsqueeze(-1), F.normalize(refined, dim=-1, eps=1e-6), proto)

        proto_exp = proto.unsqueeze(1).expand(B, T, D)
        mod = F.gelu(self.proj_mod(torch.cat([aud_desc_25hz, proto_exp], dim=-1)))
        return mod, proto

    def compute_affinity(
        self, aud_desc_25hz: torch.Tensor, prelim_pvad_25hz: torch.Tensor, vis_prior_25hz: torch.Tensor,
        *, initial_memory: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, proto = self.forward(aud_desc_25hz, prelim_pvad_25hz, vis_prior_25hz, initial_memory=initial_memory)
        e = F.normalize(self.proj_in(aud_desc_25hz), dim=-1, eps=1e-6)
        has_pin = (proto.abs().sum(dim=-1, keepdim=True) > 1e-5).to(aud_desc_25hz.dtype).expand(-1, aud_desc_25hz.shape[1])
        cos_sim = (e * proto.unsqueeze(1)).sum(dim=-1) * has_pin
        return cos_sim, has_pin


class CausalPinnedSpeakerMemory(nn.Module):
    """Strictly Causal Tri-Gated Pinned-EMA Speaker Memory (`0.5 * m_init + 0.5 * m_ema`)."""

    def __init__(
        self,
        mem_dim: int = 96,
        momentum: float = 0.94,
        open_pvad: float = 0.65,
        min_vis: float = 0.40,
        min_cos: float = 0.30,
    ) -> None:
        super().__init__()
        self.mem_dim = int(mem_dim)
        self.momentum = float(momentum)
        self.open_pvad = float(open_pvad)
        self.min_vis = float(min_vis)
        self.min_cos = float(min_cos)
        self.proj_in = nn.Linear(self.mem_dim, self.mem_dim)
        self.proj_mod = nn.Linear(self.mem_dim * 2, self.mem_dim)

    def query_step_affinity(
        self, aud_b1d: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m_init, m_ema, has_init = state
        e = F.normalize(self.proj_in(aud_b1d.squeeze(1)), dim=-1, eps=1e-6)
        pinned = F.normalize(0.5 * m_init + 0.5 * m_ema, dim=-1, eps=1e-6)
        hp = has_init.to(aud_b1d.dtype)
        cos_s = ((e * pinned).sum(dim=-1, keepdim=True) * hp)
        return cos_s, hp

    def init_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype, initial_memory: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if initial_memory is not None:
            norm_m = F.normalize(initial_memory.to(device=device, dtype=dtype), dim=-1, eps=1e-6)
            has_i = (initial_memory.abs().sum(dim=-1, keepdim=True) > 1e-6)
            return norm_m, norm_m.clone(), has_i
        z = torch.zeros((batch_size, self.mem_dim), device=device, dtype=dtype)
        return z, z.clone(), torch.zeros((batch_size, 1), device=device, dtype=torch.bool)

    def forward_step(
        self,
        aud_b1d: torch.Tensor,
        pvad_b1: torch.Tensor,
        vis_b1: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        m_init, m_ema, has_init = state
        raw = aud_b1d.squeeze(1)
        e = F.normalize(self.proj_in(raw), dim=-1, eps=1e-6)
        admit_base = (pvad_b1.squeeze(1) >= self.open_pvad) & (vis_b1.squeeze(1) >= self.min_vis)
        cos_ok = (~has_init.squeeze(1)) | ((e * m_init).sum(dim=-1) >= self.min_cos)
        admit = (admit_base & cos_ok).unsqueeze(-1)

        first_hit = admit & (~has_init)
        cont_hit = admit & has_init
        cand_ema = F.normalize(self.momentum * m_ema + (1.0 - self.momentum) * e, dim=-1, eps=1e-6)

        m_init = torch.where(first_hit, e, m_init)
        m_ema = torch.where(first_hit, e, torch.where(cont_hit, cand_ema, m_ema))
        has_init = has_init | admit

        pinned = F.normalize(0.5 * m_init + 0.5 * m_ema, dim=-1, eps=1e-6)
        proto = torch.where(has_init, pinned, torch.zeros_like(e))
        mod = F.gelu(self.proj_mod(torch.cat([raw, proto], dim=-1))).unsqueeze(1)
        return mod, proto, (m_init, m_ema, has_init)

    def forward(
        self,
        aud_desc_25hz: torch.Tensor,
        pvad_prob_25hz: torch.Tensor,
        vis_prior_25hz: torch.Tensor,
        *,
        initial_memory: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        B, T, _ = aud_desc_25hz.shape
        st = self.init_state(B, aud_desc_25hz.device, aud_desc_25hz.dtype, initial_memory)
        mods: list[torch.Tensor] = []
        proto = st[0]
        for t in range(T):
            m_t, proto, st = self.forward_step(
                aud_desc_25hz[:, t : t + 1], pvad_prob_25hz[:, t : t + 1], vis_prior_25hz[:, t : t + 1], st
            )
            mods.append(m_t)
        return torch.cat(mods, dim=1), proto, st


def apply_training_post_lock_visual_mask(
    vis_25hz: torch.Tensor,
    c_vis_25hz: torch.Tensor,
    *,
    mask_prob: float = 0.30,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Training-time post-lock feature-level occlusion augmentation (hard dropout + static decoy leakage)."""
    B, T, _ = vis_25hz.shape
    if T < 40 or mask_prob <= 0.0:
        return vis_25hz, c_vis_25hz
    v_out = vis_25hz.clone()
    c_out = c_vis_25hz.clone()
    for b in range(B):
        if float(torch.rand((), device=vis_25hz.device).item()) >= mask_prob:
            continue
        t_lock = min(T - 12, int(torch.randint(20, max(21, min(60, T // 2)), (), device=vis_25hz.device).item()))
        span = int(torch.randint(12, max(13, T - t_lock + 1), (), device=vis_25hz.device).item())
        st = int(torch.randint(t_lock, max(t_lock + 1, T - span + 1), (), device=vis_25hz.device).item())
        ed = min(T, st + span)
        if float(torch.rand((), device=vis_25hz.device).item()) < 0.50:
            v_out[b, st:ed] = 0.0
            c_out[b, st:ed] = 0.0
        else:
            decoy_t = int(torch.randint(0, max(1, t_lock), (), device=vis_25hz.device).item())
            v_out[b, st:ed] = vis_25hz[b, decoy_t : decoy_t + 1].detach()
            c_out[b, st:ed] = torch.empty((ed - st,), device=vis_25hz.device, dtype=c_vis_25hz.dtype).uniform_(0.0, 0.10)
    return v_out, c_out
