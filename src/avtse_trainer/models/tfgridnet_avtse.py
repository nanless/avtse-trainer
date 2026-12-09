"""Long-Form Silence-Suppressing `AV-TFGridNetV2` with `pVAD`-Frozen Target Speaker Memory Bank.

Key architectural mechanisms tailored for `15s–60s` 4-State (`SS/SQ/QS/QQ`) AV-TSE:
  1. Exact 4:1 Acoustic-Visual Clock Lock: STFT uses `n_fft=512, hop_length=160 (10.0ms), win_length=400`
     at `16kHz` so every `25fps (40.0ms)` visual frame aligns with exactly `4` STFT frames.
  2. Full-Band / Sub-Band Dual-Path T-F Grid Modeling (`F=257 <-> F_c=65` compressed T-F trunk with
     full-resolution `257`-bin Complex Ratio Mask + residual skip) enabling `30s+` episodes in `<8GB` VRAM.
  3. Parallel 25Hz Multimodal `pVAD` Head fusing visual jaw-lip dynamics + audio-visual synchrony.
  4. `pVAD`-Anchored Speaker Memory Bank: updates running target acoustic prototype `m_t` ONLY on
     high-confidence speaking frames (`sigmoid(pVAD) >= 0.65`) and strictly freezes `m_t` during
     target-silent (`QS/QQ`) or occluded spans so interfering talkers never hijack speaker memory.
"""
from __future__ import annotations

from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from avtse_trainer.config import TrainerConfig
from avtse_trainer.models.visual_frontend import DualStreamVisualFrontend


class _TFGridNetLiteBlock(nn.Module):
    """Dual-path Intra-Frame Spectral BiGRU + Sub-Band Temporal BiGRU + Cross-Modal FiLM Block."""

    def __init__(self, emb_dim: int = 64, hidden_dim: int = 128, vis_dim: int = 384, dropout: float = 0.1) -> None:
        super().__init__()
        # 1. Intra-frame full-band spectral modeling across compressed frequency bins F_c
        self.intra_norm = nn.GroupNorm(1, emb_dim)
        self.intra_rnn = nn.GRU(emb_dim, hidden_dim // 2, batch_first=True, bidirectional=True)
        self.intra_proj = nn.Linear(hidden_dim, emb_dim)

        # 2. Cross-modal visual conditioning (FiLM scale + shift + gated residual at 100Hz STFT rate)
        self.vis_film = nn.Linear(vis_dim, emb_dim * 2)

        # 3. Sub-band temporal modeling across long-form time steps T_stft
        self.inter_norm = nn.GroupNorm(1, emb_dim)
        self.inter_rnn = nn.GRU(emb_dim, hidden_dim // 2, batch_first=True, bidirectional=True)
        self.inter_proj = nn.Linear(hidden_dim, emb_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, vis_100hz: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: `(B, C, T_s, F_c)` T-F representation.
            vis_100hz: `(B, T_s, D_vis)` frame-synchronous visual conditioning upsampled 4x from 25Hz.
        """
        B, C, T_s, F_c = x.shape

        # Intra-frame spectral BiGRU
        h_in = self.intra_norm(x).permute(0, 2, 3, 1).reshape(B * T_s, F_c, C)
        h_sp, _ = self.intra_rnn(h_in)
        h_sp = self.intra_proj(h_sp).reshape(B, T_s, F_c, C).permute(0, 3, 1, 2)
        x = x + self.drop(h_sp)

        # Cross-modal Visual FiLM modulation across all frequency sub-bands
        gamma, beta = self.vis_film(vis_100hz).chunk(2, dim=-1)  # each (B, T_s, C)
        x = x * (1.0 + torch.tanh(gamma.transpose(1, 2).unsqueeze(-1))) + beta.transpose(1, 2).unsqueeze(-1)

        # Sub-band temporal BiGRU
        h_tn = self.inter_norm(x).permute(0, 3, 2, 1).reshape(B * F_c, T_s, C)
        h_tm, _ = self.inter_rnn(h_tn)
        h_tm = self.inter_proj(h_tm).reshape(B, F_c, T_s, C).permute(0, 3, 2, 1)
        return x + self.drop(h_tm)


class AnchoredSpeakerMemoryBank(nn.Module):
    """Causal `pVAD`-gated target speaker acoustic memory preventing interferer drift in `QS` spans."""

    def __init__(
        self,
        feat_dim: int,
        *,
        momentum: float = 0.96,
        open_pvad: float = 0.65,
    ) -> None:
        super().__init__()
        self.spk_proj = nn.Linear(feat_dim, feat_dim)
        self.mem_film = nn.Linear(feat_dim, feat_dim * 2)
        self.momentum = float(momentum)
        self.open_pvad = float(open_pvad)

    def forward(
        self,
        frame_aud_25hz: torch.Tensor,
        pvad_prob_25hz: torch.Tensor,
        initial_memory: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Update target speaker prototype ONLY when `pvad_prob >= open_pvad`; freeze during silence.

        Args:
            frame_aud_25hz: `(B, T_f, D)` pooled acoustic-visual speaker descriptor at 25Hz.
            pvad_prob_25hz: `(B, T_f)` detached target speaking probability in `[0, 1]`.
            initial_memory: Optional `(B, D)` prototype carried from previous sliding window.
        Returns:
            modulated_25hz: `(B, T_f, D)` speaker-memory-conditioned descriptor.
            final_memory: `(B, D)` updated target speaker prototype for streaming continuity.
        """
        B, T_f, D = frame_aud_25hz.shape
        cand = F.normalize(self.spk_proj(frame_aud_25hz), dim=-1, eps=1e-6)
        mem = (
            F.normalize(initial_memory, dim=-1, eps=1e-6)
            if initial_memory is not None
            else torch.zeros((B, D), device=cand.device, dtype=cand.dtype)
        )
        has_init = (
            (initial_memory.norm(dim=-1, keepdim=True) > 1e-4)
            if initial_memory is not None
            else torch.zeros((B, 1), dtype=torch.bool, device=cand.device)
        )

        mem_trace: list[torch.Tensor] = []
        # Chunked 25Hz scan (T_f=400 for 16s -> lightweight loop over 25Hz control rate)
        active_gate = (pvad_prob_25hz.detach() >= self.open_pvad).unsqueeze(-1)  # (B, T_f, 1)
        for t in range(T_f):
            ct = cand[:, t, :]
            gt = active_gate[:, t, :]
            new_mem = torch.where(has_init, self.momentum * mem + (1.0 - self.momentum) * ct, ct)
            new_mem = F.normalize(new_mem, dim=-1, eps=1e-6)
            mem = torch.where(gt, new_mem, mem)
            has_init = has_init | gt
            mem_trace.append(mem)

        mem_seq = torch.stack(mem_trace, dim=1)  # (B, T_f, D)
        g_m, b_m = self.mem_film(mem_seq).chunk(2, dim=-1)
        modulated = frame_aud_25hz * (1.0 + torch.tanh(g_m)) + b_m
        return modulated, mem


class AVTFGridNetV2(nn.Module):
    """End-to-End Dual-Stream Visual (`AV-HuBERT` + `112x112` Full-Face) + `TF-GridNetV2` AV-TSE Model."""

    def __init__(self, cfg: TrainerConfig) -> None:
        super().__init__()
        self.n_fft = int(cfg.get("separator.n_fft", 512))
        self.hop_length = int(cfg.get("separator.hop_length", 160))
        self.win_length = int(cfg.get("separator.win_length", 400))
        self.emb_dim = int(cfg.get("separator.emb_dim", 64))
        self.num_blocks = int(cfg.get("separator.num_blocks", 4))
        self.fused_vis_dim = int(cfg.get("visual.fused_dim", 384))

        self.register_buffer("stft_window", torch.hann_window(self.win_length), persistent=False)

        # 1. Unified Multi-Mode Visual Frontend (Native Zero-Fairseq AV-HuBERT + 112x112 Full-Face)
        self.visual_frontend = DualStreamVisualFrontend(
            mode=str(cfg.get("visual.mode", "dual_avhubert_face")),
            avhubert_ckpt_path=cfg.get("visual.avhubert_ckpt_path") or None,
            avhubert_output_layer=cfg.get("visual.avhubert_output_layer", 18),
            freeze_avhubert=bool(cfg.get("visual.freeze_avhubert", True)),
            unfreeze_top_k_layers=int(cfg.get("visual.unfreeze_top_k_layers", 0)),
            use_lora=bool(cfg.get("visual.use_lora", True)),
            lora_rank=int(cfg.get("visual.lora_rank", 8)),
            lora_alpha=float(cfg.get("visual.lora_alpha", 16.0)),
            face_dim=int(cfg.get("visual.face_dim", 256)),
            fused_dim=self.fused_vis_dim,
        )

        # 2. Complex STFT Encoder (2 input channels [Real, Imag] -> compressed F_c=65 T-F grid)
        self.spec_in = nn.Sequential(
            nn.Conv2d(2, self.emb_dim, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.GroupNorm(1, self.emb_dim),
            nn.GELU(),
        )
        self.freq_down = nn.Sequential(
            nn.Conv2d(self.emb_dim, self.emb_dim, kernel_size=(3, 5), stride=(1, 4), padding=(1, 2)),
            nn.GroupNorm(1, self.emb_dim),
            nn.GELU(),
        )

        hidden_dim = int(cfg.get("separator.lstm_hidden", 128))
        drop = float(cfg.get("separator.dropout", 0.10))
        split_b = max(1, self.num_blocks // 2)
        self.early_blocks = nn.ModuleList(
            [_TFGridNetLiteBlock(self.emb_dim, hidden_dim, self.fused_vis_dim, drop) for _ in range(split_b)]
        )

        # 3. Multimodal 25Hz pVAD Head + pVAD-Frozen Target Speaker Memory Bank
        self.aud_25hz_pool = nn.Linear(self.emb_dim, 128)
        self.multimodal_pvad_head = nn.Sequential(
            nn.Linear(128 + self.fused_vis_dim + 1, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        self.speaker_memory = AnchoredSpeakerMemoryBank(
            128,
            momentum=float(cfg.get("separator.memory_ema_momentum", 0.96)),
            open_pvad=float(cfg.get("separator.memory_open_pvad", 0.65)),
        )
        self.mem_to_grid = nn.Linear(128, self.emb_dim)

        self.late_blocks = nn.ModuleList(
            [
                _TFGridNetLiteBlock(self.emb_dim, hidden_dim, self.fused_vis_dim, drop)
                for _ in range(self.num_blocks - split_b)
            ]
        )

        # 4. Full-Resolution Complex Ratio Mask (cRM) Decoder + Soft Silence Attenuation
        self.freq_up = nn.Sequential(
            nn.ConvTranspose2d(self.emb_dim, self.emb_dim, kernel_size=(3, 5), stride=(1, 4), padding=(1, 2)),
            nn.GroupNorm(1, self.emb_dim),
            nn.GELU(),
        )
        self.crm_head = nn.Conv2d(self.emb_dim * 2, 2, kernel_size=(1, 1))

    def forward(
        self,
        mixture_audio: torch.Tensor,
        target_video: torch.Tensor,
        *,
        valid_frames_25hz: torch.Tensor | None = None,
        initial_speaker_memory: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """
        Args:
            mixture_audio: `(B, T_samples)` float32 @ 16kHz (`T_samples == T_frames * 640`).
            target_video: `(B, T_frames, 3, 112, 112)` float32 in `[0, 1]` @ 25fps.
            valid_frames_25hz: Optional `(B,)` valid frame count before batch zero-padding.
            initial_speaker_memory: Optional `(B, 128)` speaker prototype from prior chunk.
        """
        B, T_f = target_video.shape[:2]
        n_samples = T_f * 640
        mix_wav = mixture_audio[:, :n_samples]

        # 1. Visual dual-stream encoding at 25Hz (40ms)
        vis_out = self.visual_frontend(target_video, valid_frames_25hz=valid_frames_25hz)
        vis_25hz = vis_out["visual_feat_25hz"]               # (B, T_f, D_vis)
        vis_pvad_prior = vis_out["visual_pvad_logits_25hz"]  # (B, T_f)

        # 2. Exact float32 STFT (disabled autocast for cuFFT stability under bfloat16 AMP)
        with torch.amp.autocast(device_type=mix_wav.device.type, enabled=False):
            mix_f32 = mix_wav.float()
            win = self.stft_window.to(device=mix_f32.device, dtype=torch.float32)
            spec = torch.stft(
                mix_f32,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=win,
                center=True,
                return_complex=True,
            )  # (B, F=257, T_stft = 4*T_f + 1)
            spec_ri = torch.stack([spec.real, spec.imag], dim=1)  # (B, 2, F, T_stft)

        # Transpose to (B, 2, T_stft, F)
        x_in = spec_ri.permute(0, 1, 3, 2).to(dtype=vis_25hz.dtype)
        T_stft, F_bins = x_in.shape[2], x_in.shape[3]

        # Upsample 25Hz visual stream 4x to match T_stft (100Hz = 10ms hop)
        vis_100hz = F.interpolate(
            vis_25hz.transpose(1, 2), size=T_stft, mode="linear", align_corners=False
        ).transpose(1, 2)

        skip_full = self.spec_in(x_in)  # (B, C, T_stft, 257)
        grid = self.freq_down(skip_full)  # (B, C, T_stft, 65)

        for blk in self.early_blocks:
            grid = blk(grid, vis_100hz)

        # 3. Pool intermediate T-F features to 25Hz, predict multimodal pVAD & update Anchored Speaker Memory
        pooled_100hz = grid.mean(dim=-1)  # (B, C, T_stft)
        pooled_25hz = F.interpolate(pooled_100hz, size=T_f, mode="linear", align_corners=False).transpose(1, 2)
        aud_desc_25hz = F.gelu(self.aud_25hz_pool(pooled_25hz))  # (B, T_f, 128)

        pvad_logits_25hz = self.multimodal_pvad_head(
            torch.cat([aud_desc_25hz, vis_25hz, vis_pvad_prior.unsqueeze(-1)], dim=-1)
        ).squeeze(-1)
        pvad_prob_25hz = torch.sigmoid(pvad_logits_25hz)

        mem_mod_25hz, updated_memory = self.speaker_memory(
            aud_desc_25hz, pvad_prob_25hz, initial_memory=initial_speaker_memory
        )
        mem_bias_100hz = F.interpolate(
            self.mem_to_grid(mem_mod_25hz).transpose(1, 2),
            size=T_stft,
            mode="linear",
            align_corners=False,
        ).unsqueeze(-1)
        grid = grid + mem_bias_100hz

        for blk in self.late_blocks:
            grid = blk(grid, vis_100hz)

        up_grid = self.freq_up(grid)[..., :F_bins]
        # Bounded hyperbolic tangent Complex Ratio Mask (scale=2.0 allows early-reflection phase restoration)
        crm = 2.0 * torch.tanh(self.crm_head(torch.cat([up_grid, skip_full], dim=1)))  # (B, 2, T_stft, F)

        # Differentiable soft pVAD envelope floor in STFT domain assists clean silent suppression
        pvad_100hz = F.interpolate(
            pvad_prob_25hz.view(B, 1, T_f), size=T_stft, mode="linear", align_corners=False
        ).unsqueeze(-1)
        soft_presence = 0.02 + 0.98 * pvad_100hz
        crm = crm * soft_presence

        # 4. Exact Complex Multiplication & float32 iSTFT back to time domain
        with torch.amp.autocast(device_type=mix_wav.device.type, enabled=False):
            crm_f32 = crm.permute(0, 1, 3, 2).float()  # (B, 2, F, T_stft)
            mr, mi = crm_f32[:, 0], crm_f32[:, 1]
            sr_in, si_in = spec.real, spec.imag
            est_real = sr_in * mr - si_in * mi
            est_imag = sr_in * mi + si_in * mr
            est_complex = torch.complex(est_real, est_imag)
            est_wav = torch.istft(
                est_complex,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=win,
                center=True,
                length=n_samples,
            )

        return {
            "est_audio": est_wav,                                # (B, T_samples) float32
            "pvad_logits_25hz": pvad_logits_25hz.float(),        # (B, T_f) float32
            "pvad_prob_25hz": pvad_prob_25hz.float(),            # (B, T_f) float32
            "lip_gate_alpha_25hz": vis_out["lip_gate_alpha_25hz"].float(),
            "distill_loss": vis_out["distill_loss"].float(),
            "speaker_memory": updated_memory.detach(),           # (B, 128)
        }
