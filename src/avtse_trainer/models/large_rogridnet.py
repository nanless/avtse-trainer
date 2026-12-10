"""Model A (`Large` Offline SOTA): `AVRoGridNetLarge` — Psychoacoustic ERB Tri-Path RoPE-Locoformer.

Combines:
  - Zero-Fairseq `AV-HuBERT Large` 24-layer SUPERB normalized layer-weighted sum + Rank-8 `LoRA`
    fused with `112x112` Full-Face kinematics via occlusion-aware confidence gate.
  - 48-Band Psychoacoustic ERB Sub-Band Split (`n_fft=512`, `F=257 -> K=48` bands).
  - `B` Tri-Path `RoPE-GridNet-Locoformer` blocks (Intra-Band BiGRU + RoPE-MHSA + ConvSwiGLU,
    Inter-Frame Macaron ConvSwiGLU + RoPE-MHSA, Cross-Modal Gated Visual FiLM).
  - Bidirectional Tri-Gated Cosine-Verified Speaker Memory (`EvoTSE` anti-poisoning).
  - Unbounded GLU Complex Ratio Mask + `pVAD`-Gated Complex Residual + Post-ISTFT reconstruction.
"""
from __future__ import annotations

from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from avtse_trainer.config import TrainerConfig
from avtse_trainer.models.erb_bandsplit import PsychoacousticERBBandSplit, UnboundedGLUCRMHead
from avtse_trainer.models.rope_blocks import TriPathRoPELocoformerBlock
from avtse_trainer.models.speaker_memory import BidirectionalVerifiedSpeakerMemory, apply_training_post_lock_visual_mask
from avtse_trainer.models.visual_frontend import DualStreamVisualFrontend


class AVRoGridNetLarge(nn.Module):
    """Offline High-Fidelity Long-Form Audio-Visual Target Speaker Extraction Model (`Large` Edition)."""

    arch_name: str = "av_rogridnet_large"
    is_causal_streaming: bool = False

    def __init__(self, cfg: TrainerConfig) -> None:
        super().__init__()
        self.n_fft = int(cfg.get("separator.n_fft", 512))
        self.hop_length = int(cfg.get("separator.hop_length", 160))
        self.win_length = int(cfg.get("separator.win_length", 400))
        self.n_bands = int(cfg.get("separator.n_erb_bands", 48))
        self.emb_dim = int(cfg.get("separator.emb_dim", 96))
        self.num_blocks = int(cfg.get("separator.num_blocks", 6))
        hidden_dim = int(cfg.get("separator.lstm_hidden", 192))
        attn_heads = int(cfg.get("separator.attn_heads", 4))
        drop = float(cfg.get("separator.dropout", 0.08))
        self.fused_vis_dim = int(cfg.get("visual.fused_dim", 384))

        self.register_buffer("stft_window", torch.hann_window(self.win_length), persistent=False)

        self.visual_frontend = DualStreamVisualFrontend(
            mode=str(cfg.get("visual.mode", "dual_avhubert_face")),
            avhubert_ckpt_path=cfg.get("visual.avhubert_ckpt_path") or None,
            avhubert_output_layer=cfg.get("visual.avhubert_output_layer", 24),
            use_superb_layer_sum=bool(cfg.get("visual.use_superb_layer_sum", True)),
            freeze_avhubert=bool(cfg.get("visual.freeze_avhubert", True)),
            unfreeze_top_k_layers=int(cfg.get("visual.unfreeze_top_k_layers", 0)),
            use_lora=bool(cfg.get("visual.use_lora", True)),
            lora_rank=int(cfg.get("visual.lora_rank", 8)),
            lora_alpha=float(cfg.get("visual.lora_alpha", 16.0)),
            face_dim=int(cfg.get("visual.face_dim", 256)),
            fused_dim=self.fused_vis_dim,
        )

        self.erb_split = PsychoacousticERBBandSplit(self.n_fft, self.n_bands, self.emb_dim)
        split_b = max(1, self.num_blocks // 2)
        self.early_blocks = nn.ModuleList(
            [
                TriPathRoPELocoformerBlock(self.emb_dim, hidden_dim, self.fused_vis_dim, attn_heads, drop)
                for _ in range(split_b)
            ]
        )
        self.aud_25hz_pool = nn.Linear(self.emb_dim, 128)
        self.prelim_pvad_head = nn.Linear(128 + self.fused_vis_dim + 2, 1)
        self.multimodal_pvad_head = nn.Sequential(
            nn.Linear(128 + self.fused_vis_dim + 4, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        self.speaker_memory = BidirectionalVerifiedSpeakerMemory(
            128,
            open_pvad=float(cfg.get("separator.memory_open_pvad", 0.65)),
            min_vis=0.40,
            min_cos=0.35,
        )
        self.mem_to_grid = nn.Linear(128, self.emb_dim)
        self.late_blocks = nn.ModuleList(
            [
                TriPathRoPELocoformerBlock(self.emb_dim, hidden_dim, self.fused_vis_dim, attn_heads, drop)
                for _ in range(self.num_blocks - split_b)
            ]
        )
        self.decoder = UnboundedGLUCRMHead(self.n_fft, self.n_bands, self.emb_dim)

    def latency_report(self) -> dict[str, float | str]:
        return {
            "edition": "Large (Offline SOTA)",
            "arch": self.arch_name,
            "causal_streaming": 0.0,
            "wola_delay_ms": 0.0,
            "bimodal_chunk_latency_ms": float(16000.0),  # Full 16.0s bidirectional context window
        }

    def forward(
        self,
        mixture_audio: torch.Tensor,
        target_video: torch.Tensor,
        *,
        valid_frames_25hz: torch.Tensor | None = None,
        initial_speaker_memory: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        B, T_f = target_video.shape[:2]
        n_samples = T_f * 640
        mix_wav = mixture_audio[:, :n_samples]

        vis_out = self.visual_frontend(target_video, valid_frames_25hz=valid_frames_25hz)
        vis_raw = vis_out["visual_feat_25hz"]
        vis_pvad_prior = vis_out["visual_pvad_logits_25hz"]
        c_vis = vis_out["vis_prior_25hz"]
        if self.training:
            vis_raw, c_vis = apply_training_post_lock_visual_mask(vis_raw, c_vis, mask_prob=0.30)
        vis_25hz = vis_raw * c_vis.unsqueeze(-1)

        with torch.amp.autocast(device_type=mix_wav.device.type, enabled=False):
            mix_f32 = mix_wav.float()
            win = self.stft_window.to(device=mix_f32.device, dtype=torch.float32)
            spec = torch.stft(mix_f32, self.n_fft, self.hop_length, self.win_length, window=win, center=True, return_complex=True)
            spec_ri = torch.stack([spec.real, spec.imag], dim=1)

        x_in = spec_ri.permute(0, 1, 3, 2).to(dtype=vis_25hz.dtype)
        T_stft = x_in.shape[2]
        vis_100hz = F.interpolate(vis_25hz.transpose(1, 2), size=T_stft, mode="linear", align_corners=False).transpose(1, 2)

        grid = self.erb_split(x_in)
        for blk in self.early_blocks:
            grid = blk(grid, vis_100hz)

        pooled_25hz = F.interpolate(grid.mean(dim=-1), size=T_f, mode="linear", align_corners=False).transpose(1, 2)
        aud_desc_25hz = F.gelu(self.aud_25hz_pool(pooled_25hz))
        prelim_p = torch.sigmoid(self.prelim_pvad_head(torch.cat([aud_desc_25hz, vis_25hz, (vis_pvad_prior * c_vis).unsqueeze(-1), c_vis.unsqueeze(-1)], dim=-1)).squeeze(-1))
        mem_cos_25hz, has_pin_25hz = self.speaker_memory.compute_affinity(aud_desc_25hz, prelim_p, c_vis, initial_memory=initial_speaker_memory)

        pvad_logits_25hz = self.multimodal_pvad_head(
            torch.cat([aud_desc_25hz, vis_25hz, (vis_pvad_prior * c_vis).unsqueeze(-1), c_vis.unsqueeze(-1), mem_cos_25hz.unsqueeze(-1), has_pin_25hz.unsqueeze(-1)], dim=-1)
        ).squeeze(-1)
        pvad_prob_25hz = torch.sigmoid(pvad_logits_25hz)

        mem_mod_25hz, updated_memory = self.speaker_memory(aud_desc_25hz, pvad_prob_25hz, c_vis, initial_memory=initial_speaker_memory)
        mem_bias_100hz = F.interpolate(self.mem_to_grid(mem_mod_25hz).transpose(1, 2), size=T_stft, mode="linear", align_corners=False).unsqueeze(-1)
        grid = grid + mem_bias_100hz

        for blk in self.late_blocks:
            grid = blk(grid, vis_100hz)

        crm_ri, res_ri = self.decoder(grid)
        pvad_100hz = F.interpolate(pvad_prob_25hz.view(B, 1, T_f), size=T_stft, mode="linear", align_corners=False).unsqueeze(-1)
        crm_ri = crm_ri * (0.15 + 0.85 * pvad_100hz)
        res_ri = res_ri * pvad_100hz

        with torch.amp.autocast(device_type=mix_wav.device.type, enabled=False):
            cf = crm_ri.permute(0, 1, 3, 2).float()
            rf = res_ri.permute(0, 1, 3, 2).float()
            sr_in, si_in = spec.real, spec.imag
            est_wav = torch.istft(
                torch.complex(sr_in * cf[:, 0] - si_in * cf[:, 1] + rf[:, 0], sr_in * cf[:, 1] + si_in * cf[:, 0] + rf[:, 1]),
                n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.win_length, window=win, center=True, length=n_samples,
            )

        return {
            "est_audio": est_wav,
            "pvad_logits_25hz": pvad_logits_25hz.float(),
            "pvad_prob_25hz": pvad_prob_25hz.float(),
            "vis_rel_logits_25hz": vis_out["vis_rel_logits_25hz"].float(),
            "vis_prior_25hz": c_vis.float(),
            "lip_gate_alpha_25hz": vis_out["lip_gate_alpha_25hz"].float(),
            "distill_loss": vis_out["distill_loss"].float(),
            "speaker_memory": updated_memory.detach(),
        }
