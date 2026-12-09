"""Dual-Stream Full-Face (`112x112`) + `AV-HuBERT` Lip (`88x88`) Visual Frontend & Distillation."""
from __future__ import annotations

from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from avtse_curator.visual.face_lip_bridge import (
    LightweightFullFaceKinematicsEncoder,
    split_face_and_avhubert_lip,
)
from avtse_trainer.models.avhubert_native import NativeAVHuBERTVisualEncoder


class SymmetricVisualAdapter(nn.Module):
    """Symmetric `Conv1d` adapter mitigating foundation-model transplant rejection (`AVHuMAR-TSE`)."""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.in_norm = nn.LayerNorm(in_dim)
        self.down = nn.Conv1d(in_dim, out_dim, kernel_size=3, padding=1)
        self.dw = nn.Conv1d(out_dim, out_dim, kernel_size=5, padding=2, groups=out_dim)
        self.pw = nn.Conv1d(out_dim, out_dim, kernel_size=1)
        self.drop = nn.Dropout(dropout)
        self.out_norm = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, in_dim)
        h = F.gelu(self.down(self.in_norm(x).transpose(1, 2)))
        h = h + self.drop(self.pw(F.gelu(self.dw(h))))
        return self.out_norm(h.transpose(1, 2))


class DualStreamVisualFrontend(nn.Module):
    """Unified Multi-Mode Visual Frontend supporting:
      1. `dual_avhubert_face`        : `88x88` AV-HuBERT Lip + `112x112` Full-Face + Occlusion Gate
      2. `distilled_fullface_student`: Fast `112x112` Full-Face Student (+ optional AV-HuBERT Teacher distill)
      3. `lip_only_avhubert`         : `88x88` AV-HuBERT Lip only
    """

    def __init__(
        self,
        *,
        mode: str = "dual_avhubert_face",
        avhubert_ckpt_path: str | None = None,
        avhubert_output_layer: int | None = 18,
        freeze_avhubert: bool = True,
        unfreeze_top_k_layers: int = 0,
        use_lora: bool = True,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        face_dim: int = 256,
        fused_dim: int = 384,
        fallback_lip_dim: int = 256,
    ) -> None:
        super().__init__()
        if mode not in ("dual_avhubert_face", "distilled_fullface_student", "lip_only_avhubert"):
            raise ValueError(f"Unsupported visual.mode: {mode!r}")
        self.mode = mode
        self.fused_dim = int(fused_dim)
        self.face_dim = int(face_dim)

        need_avhubert = (mode in ("dual_avhubert_face", "lip_only_avhubert")) or bool(avhubert_ckpt_path)
        self.avhubert: NativeAVHuBERTVisualEncoder | None = None
        self.avhubert_info: dict[str, Any] = {"loaded_pretrained": False}

        if need_avhubert:
            is_teacher_only = mode == "distilled_fullface_student"
            self.avhubert, self.avhubert_info = NativeAVHuBERTVisualEncoder.from_pretrained_or_init(
                avhubert_ckpt_path,
                output_layer=avhubert_output_layer,
                freeze_base=True if is_teacher_only else freeze_avhubert,
                unfreeze_top_k_layers=0 if is_teacher_only else unfreeze_top_k_layers,
                use_lora=False if is_teacher_only else use_lora,
                lora_rank=lora_rank,
                lora_alpha=lora_alpha,
                fallback_embed_dim=fallback_lip_dim,
            )
            lip_dim = self.avhubert.embed_dim
            self.lip_adapter: nn.Module | None = SymmetricVisualAdapter(lip_dim, fused_dim)
        else:
            lip_dim = fallback_lip_dim
            self.lip_adapter = None

        if mode in ("dual_avhubert_face", "distilled_fullface_student"):
            self.face_encoder: nn.Module | None = LightweightFullFaceKinematicsEncoder(out_dim=face_dim)
            self.face_adapter: nn.Module | None = SymmetricVisualAdapter(face_dim, fused_dim)
        else:
            self.face_encoder = None
            self.face_adapter = None

        if mode == "dual_avhubert_face":
            self.alpha_gate: nn.Module | None = nn.Sequential(
                nn.Linear(fused_dim * 2 + 1, fused_dim),
                nn.Sigmoid(),
            )
        else:
            self.alpha_gate = None

        if mode == "distilled_fullface_student" and self.avhubert is not None:
            self.student_to_teacher_proj: nn.Module | None = nn.Linear(fused_dim, lip_dim)
        else:
            self.student_to_teacher_proj = None

        self.out_norm = nn.LayerNorm(fused_dim)
        pvad_in = fused_dim + (face_dim if self.face_encoder is not None else 0)
        self.visual_pvad_head = nn.Linear(pvad_in, 1)

    def forward(
        self,
        target_video_rgb: torch.Tensor,
        *,
        valid_frames_25hz: torch.Tensor | None = None,
        compute_distill_loss: bool = True,
    ) -> dict[str, torch.Tensor]:
        B, T = target_video_rgb.shape[:2]
        pad_mask = None
        if valid_frames_25hz is not None:
            t_idx = torch.arange(T, device=target_video_rgb.device).unsqueeze(0)
            pad_mask = t_idx >= valid_frames_25hz.to(target_video_rgb.device).unsqueeze(1)

        full_face_5d, lip_88_5d, vis_prior = split_face_and_avhubert_lip(
            target_video_rgb, valid_frames_25hz=valid_frames_25hz
        )

        distill_loss = target_video_rgb.new_zeros(())

        if self.mode == "lip_only_avhubert":
            assert self.avhubert is not None and self.lip_adapter is not None
            raw_lip = self.avhubert(lip_88_5d, padding_mask_25hz=pad_mask)
            fused = self.out_norm(self.lip_adapter(raw_lip))
            vis_pvad = self.visual_pvad_head(fused).squeeze(-1)
            return {
                "visual_feat_25hz": fused,
                "visual_pvad_logits_25hz": vis_pvad,
                "lip_gate_alpha_25hz": torch.ones((B, T), device=fused.device, dtype=fused.dtype),
                "distill_loss": distill_loss,
            }

        assert self.face_encoder is not None and self.face_adapter is not None
        face_raw = self.face_encoder(full_face_5d)
        face_h = self.face_adapter(face_raw)

        if self.mode == "distilled_fullface_student":
            fused = self.out_norm(face_h)
            if self.training and compute_distill_loss and self.avhubert is not None and self.student_to_teacher_proj is not None:
                self.avhubert.eval()
                with torch.no_grad():
                    teacher_lip = self.avhubert(lip_88_5d, padding_mask_25hz=pad_mask)
                pred_lip = self.student_to_teacher_proj(fused)
                cos_sim = F.cosine_similarity(pred_lip, teacher_lip, dim=-1)
                if pad_mask is not None:
                    valid_m = (~pad_mask).float()
                    distill_loss = ((1.0 - cos_sim) * valid_m).sum() / valid_m.sum().clamp_min(1.0)
                else:
                    distill_loss = (1.0 - cos_sim).mean()
            vis_pvad = self.visual_pvad_head(torch.cat([fused, face_raw], dim=-1)).squeeze(-1)
            return {
                "visual_feat_25hz": fused,
                "visual_pvad_logits_25hz": vis_pvad,
                "lip_gate_alpha_25hz": torch.zeros((B, T), device=fused.device, dtype=fused.dtype),
                "distill_loss": distill_loss,
            }

        # Default SOTA: `dual_avhubert_face`
        assert self.avhubert is not None and self.lip_adapter is not None and self.alpha_gate is not None
        has_trainable_lip = any(p.requires_grad for p in self.avhubert.parameters())
        if not has_trainable_lip:
            self.avhubert.eval()
            with torch.no_grad():
                raw_lip = self.avhubert(lip_88_5d, padding_mask_25hz=pad_mask)
        else:
            raw_lip = self.avhubert(lip_88_5d, padding_mask_25hz=pad_mask)

        lip_h = self.lip_adapter(raw_lip)
        alpha = self.alpha_gate(torch.cat([lip_h, face_h, vis_prior.unsqueeze(-1)], dim=-1))
        fused = self.out_norm(alpha * lip_h + (1.0 - alpha) * face_h)
        vis_pvad = self.visual_pvad_head(torch.cat([fused, face_raw], dim=-1)).squeeze(-1)

        return {
            "visual_feat_25hz": fused,
            "visual_pvad_logits_25hz": vis_pvad,
            "lip_gate_alpha_25hz": alpha.mean(dim=-1),
            "distill_loss": distill_loss,
        }
