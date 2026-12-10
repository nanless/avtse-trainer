"""Dual-Stream Full-Face (`112x112`) + `AV-HuBERT` Lip (`88x88`) Visual Frontend & Distillation.

Supports 4 modes:
  1. `dual_avhubert_face`        : `88x88` AV-HuBERT Lip (with SUPERB layer sum + LoRA) + `112x112` Full-Face
  2. `causal_dual_student`       : Strictly causal 2D-ConvNeXt + Left-Padded TCN Student (0 AV-HuBERT deploy params!)
  3. `distilled_fullface_student`: Non-causal `112x112` Full-Face Student (+ optional AV-HuBERT Teacher distill)
  4. `lip_only_avhubert`         : `88x88` AV-HuBERT Lip only
"""
from __future__ import annotations

from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from avtse_curator.visual.face_lip_bridge import (
    LightweightFullFaceKinematicsEncoder,
    split_face_and_avhubert_lip,
)
from avtse_trainer.models.avhubert_native import (
    AVHuBERTSUPERBLayerPool,
    NativeAVHuBERTVisualEncoder,
)
from avtse_trainer.models.causal_visual_student import CausalDualFaceLipStudent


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
        h = F.gelu(self.down(self.in_norm(x).transpose(1, 2)))
        h = h + self.drop(self.pw(F.gelu(self.dw(h))))
        return self.out_norm(h.transpose(1, 2))


class DualStreamVisualFrontend(nn.Module):
    """Unified Visual Frontend for Offline Large (`AV-HuBERT` SUPERB+LoRA) and Causal Streaming Student."""

    def __init__(
        self,
        *,
        mode: str = "dual_avhubert_face",
        avhubert_ckpt_path: str | None = None,
        avhubert_output_layer: int | None = 18,
        use_superb_layer_sum: bool = True,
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
        valid_modes = (
            "dual_avhubert_face",
            "causal_dual_student",
            "distilled_fullface_student",
            "lip_only_avhubert",
        )
        if mode not in valid_modes:
            raise ValueError(f"Unsupported visual.mode: {mode!r}")
        self.mode = mode
        self.fused_dim = int(fused_dim)
        self.face_dim = int(face_dim)
        self.avhubert_output_layer = avhubert_output_layer
        self.use_superb_layer_sum = bool(use_superb_layer_sum)
        self._distill_teacher: list[NativeAVHuBERTVisualEncoder] = []
        self.avhubert: NativeAVHuBERTVisualEncoder | None = None
        self.layer_pool: AVHuBERTSUPERBLayerPool | None = None
        self.avhubert_info: dict[str, Any] = {"loaded_pretrained": False}
        self.causal_student: CausalDualFaceLipStudent | None = None

        if mode == "causal_dual_student":
            self.causal_student = CausalDualFaceLipStudent(stem_dim=face_dim, fused_dim=fused_dim)
            if avhubert_ckpt_path:
                teacher, self.avhubert_info = NativeAVHuBERTVisualEncoder.from_pretrained_or_init(
                    avhubert_ckpt_path,
                    output_layer=avhubert_output_layer,
                    freeze_base=True,
                    use_lora=False,
                    fallback_embed_dim=fallback_lip_dim,
                )
                teacher.eval()
                self._distill_teacher = [teacher]
                self.student_to_teacher_proj: nn.Module | None = nn.Linear(fused_dim, teacher.embed_dim)
            else:
                self.student_to_teacher_proj = None
            return

        need_avh = (mode in ("dual_avhubert_face", "lip_only_avhubert")) or bool(avhubert_ckpt_path)
        if need_avh:
            t_only = mode == "distilled_fullface_student"
            self.avhubert, self.avhubert_info = NativeAVHuBERTVisualEncoder.from_pretrained_or_init(
                avhubert_ckpt_path,
                output_layer=None if (use_superb_layer_sum and not t_only) else avhubert_output_layer,
                freeze_base=True if t_only else freeze_avhubert,
                unfreeze_top_k_layers=0 if t_only else unfreeze_top_k_layers,
                use_lora=False if t_only else use_lora,
                lora_rank=lora_rank,
                lora_alpha=lora_alpha,
                fallback_embed_dim=fallback_lip_dim,
            )
            lip_dim = self.avhubert.embed_dim
            if use_superb_layer_sum and not t_only:
                max_l = self.avhubert.num_layers if avhubert_output_layer is None else min(
                    self.avhubert.num_layers, int(avhubert_output_layer)
                )
                self.layer_pool = AVHuBERTSUPERBLayerPool(max_l, lip_dim)
            self.lip_adapter: nn.Module | None = None if t_only else SymmetricVisualAdapter(lip_dim, fused_dim)
        else:
            lip_dim = fallback_lip_dim
            self.lip_adapter = None

        if mode in ("dual_avhubert_face", "distilled_fullface_student"):
            self.face_encoder: nn.Module | None = LightweightFullFaceKinematicsEncoder(out_dim=face_dim)
            self.face_adapter: nn.Module | None = SymmetricVisualAdapter(face_dim, fused_dim)
        else:
            self.face_encoder = None
            self.face_adapter = None

        self.alpha_gate: nn.Module | None = (
            nn.Sequential(nn.Linear(fused_dim * 2 + 1, fused_dim), nn.Sigmoid())
            if mode == "dual_avhubert_face"
            else None
        )
        self.student_to_teacher_proj = (
            nn.Linear(fused_dim, lip_dim)
            if (mode == "distilled_fullface_student" and self.avhubert is not None)
            else None
        )
        self.out_norm = nn.LayerNorm(fused_dim)
        pvad_in = fused_dim + (face_dim if self.face_encoder is not None else 0)
        self.visual_pvad_head = nn.Linear(pvad_in, 1)
        self.lip_rel_head = nn.Sequential(nn.Linear(fused_dim + 1, 64), nn.GELU(), nn.Linear(64, 1))
        nn.init.constant_(self.lip_rel_head[-1].bias, 2.0)

    def _encode_avhubert(self, lip_88_5d: torch.Tensor, pad_mask: torch.Tensor | None) -> torch.Tensor:
        assert self.avhubert is not None
        trainable = any(p.requires_grad for p in self.avhubert.parameters())
        if not trainable:
            self.avhubert.eval()
        ctx = torch.enable_grad() if trainable else torch.no_grad()
        with ctx:
            if self.layer_pool is not None:
                layers = self.avhubert.forward_all_layers(
                    lip_88_5d, padding_mask_25hz=pad_mask, max_layer=self.avhubert_output_layer
                )
            else:
                single = self.avhubert(lip_88_5d, padding_mask_25hz=pad_mask)
                return single
        return self.layer_pool(layers)

    def _distill_loss(
        self, student_feat: torch.Tensor, lip_88_5d: torch.Tensor, pad_mask: torch.Tensor | None, teacher: NativeAVHuBERTVisualEncoder
    ) -> torch.Tensor:
        assert self.student_to_teacher_proj is not None
        teacher.to(lip_88_5d.device)
        teacher.eval()
        with torch.no_grad():
            t_feat = teacher(lip_88_5d, padding_mask_25hz=pad_mask)
        pred = self.student_to_teacher_proj(student_feat)
        cos_d = 1.0 - F.cosine_similarity(pred, t_feat, dim=-1)
        l1_d = F.l1_loss(
            F.layer_norm(pred, (pred.shape[-1],)),
            F.layer_norm(t_feat, (t_feat.shape[-1],)),
            reduction="none",
        ).mean(dim=-1)
        per_t = 0.5 * cos_d + 0.5 * l1_d
        if pad_mask is not None:
            vm = (~pad_mask).float()
            return (per_t * vm).sum() / vm.sum().clamp_min(1.0)
        return per_t.mean()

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
        distill_loss = target_video_rgb.new_zeros(())

        if self.mode == "causal_dual_student":
            assert self.causal_student is not None
            sout = self.causal_student(target_video_rgb, valid_frames_25hz=valid_frames_25hz)
            if self.training and compute_distill_loss and self._distill_teacher and self.student_to_teacher_proj is not None:
                distill_loss = self._distill_loss(
                    sout["visual_feat_25hz"], sout["lip_88_5d"], pad_mask, self._distill_teacher[0]
                )
            return {
                "visual_feat_25hz": sout["visual_feat_25hz"],
                "visual_pvad_logits_25hz": sout["visual_pvad_logits_25hz"],
                "lip_gate_alpha_25hz": sout["lip_gate_alpha_25hz"],
                "vis_prior_25hz": sout["vis_prior_25hz"],
                "vis_rel_logits_25hz": sout["vis_rel_logits_25hz"],
                "frame_presence_25hz": sout["frame_presence_25hz"],
                "distill_loss": distill_loss,
            }

        full_face_5d, lip_88_5d, vis_prior = split_face_and_avhubert_lip(
            target_video_rgb, valid_frames_25hz=valid_frames_25hz
        )
        if self.mode == "lip_only_avhubert":
            assert self.lip_adapter is not None
            fused = self.out_norm(self.lip_adapter(self._encode_avhubert(lip_88_5d, pad_mask)))
            return {
                "visual_feat_25hz": fused,
                "visual_pvad_logits_25hz": self.visual_pvad_head(fused).squeeze(-1),
                "lip_gate_alpha_25hz": torch.ones((B, T), device=fused.device, dtype=fused.dtype),
                "vis_rel_logits_25hz": (vrel := self.lip_rel_head(torch.cat([fused, vis_prior.unsqueeze(-1)], dim=-1)).squeeze(-1)),
                "frame_presence_25hz": vis_prior,
                "vis_prior_25hz": vis_prior * torch.sigmoid(vrel),
                "distill_loss": distill_loss,
            }

        assert self.face_encoder is not None and self.face_adapter is not None
        face_raw = self.face_encoder(full_face_5d)
        face_h = self.face_adapter(face_raw)
        if self.mode == "distilled_fullface_student":
            fused = self.out_norm(face_h)
            if self.training and compute_distill_loss and self.avhubert is not None and self.student_to_teacher_proj is not None:
                distill_loss = self._distill_loss(fused, lip_88_5d, pad_mask, self.avhubert)
            return {
                "visual_feat_25hz": fused,
                "visual_pvad_logits_25hz": self.visual_pvad_head(torch.cat([fused, face_raw], dim=-1)).squeeze(-1),
                "lip_gate_alpha_25hz": torch.zeros((B, T), device=fused.device, dtype=fused.dtype),
                "vis_rel_logits_25hz": (vrel := self.lip_rel_head(torch.cat([fused, vis_prior.unsqueeze(-1)], dim=-1)).squeeze(-1)),
                "frame_presence_25hz": vis_prior,
                "vis_prior_25hz": vis_prior * torch.sigmoid(vrel),
                "distill_loss": distill_loss,
            }

        assert self.lip_adapter is not None and self.alpha_gate is not None
        lip_h = self.lip_adapter(self._encode_avhubert(lip_88_5d, pad_mask))
        alpha = self.alpha_gate(torch.cat([lip_h, face_h, vis_prior.unsqueeze(-1)], dim=-1))
        fused = self.out_norm(alpha * lip_h + (1.0 - alpha) * face_h)
        return {
            "visual_feat_25hz": fused,
            "visual_pvad_logits_25hz": self.visual_pvad_head(torch.cat([fused, face_raw], dim=-1)).squeeze(-1),
            "lip_gate_alpha_25hz": alpha.mean(dim=-1),
            "vis_rel_logits_25hz": (vrel := self.lip_rel_head(torch.cat([fused, vis_prior.unsqueeze(-1)], dim=-1)).squeeze(-1)),
            "frame_presence_25hz": vis_prior,
            "vis_prior_25hz": vis_prior * torch.sigmoid(vrel),
            "distill_loss": distill_loss,
        }
