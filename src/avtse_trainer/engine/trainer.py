"""DDP Mixed-Precision (`bf16`) Trainer with Warmup EMA, Decoupled AdamW, Multi-Res Loss & 4-Regime Eval."""
from __future__ import annotations

import contextlib
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from avtse_trainer.config import TrainerConfig
from avtse_trainer.engine.inference import apply_causal_hysteresis_hold
from avtse_trainer.engine.profiler_and_eval import compute_4regime_episode_metrics
from avtse_trainer.losses.multires_silence_loss import MultiResSilenceAwareAVTSELoss


class ModelEMA:
    """Memory-efficient EMA with warmup decay ramp `min(decay, (1 + step) / (10 + step))`."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = float(decay)
        self.num_updates = 0
        self.shadow_params: dict[str, torch.Tensor] = {
            name: p.detach().clone()
            for name, p in model.named_parameters()
            if p.requires_grad and p.dtype.is_floating_point
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        eff_decay = min(self.decay, float(1 + self.num_updates) / float(10 + self.num_updates))
        raw = model.module if isinstance(model, DDP) else model
        for name, p in raw.named_parameters():
            if name in self.shadow_params:
                self.shadow_params[name].mul_(eff_decay).add_(p.detach(), alpha=1.0 - eff_decay)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.cpu() for k, v in self.shadow_params.items()}

    @contextlib.contextmanager
    def apply_to(self, model: nn.Module):
        raw = model.module if isinstance(model, DDP) else model
        backup: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, p in raw.named_parameters():
                if name in self.shadow_params:
                    backup[name] = p.detach().clone()
                    p.copy_(self.shadow_params[name])
        try:
            yield raw
        finally:
            with torch.no_grad():
                for name, p in raw.named_parameters():
                    if name in backup:
                        p.copy_(backup[name])


def _no_weight_decay(name: str, p: nn.Parameter) -> bool:
    if p.ndim <= 1 or name.endswith(".bias"):
        return True
    return any(tok in name for tok in ("norm", "lora_", "layer_logits"))


def build_differential_optimizer(model: nn.Module, cfg: TrainerConfig) -> torch.optim.Optimizer:
    """Differential-LR AdamW excluding norms, biases, LoRA & SUPERB simplex logits from weight decay."""
    lr_sep = float(cfg.get("optim.lr_separator", 1e-3))
    lr_face = float(cfg.get("optim.lr_visual_face", 1e-3))
    lr_hubert = float(cfg.get("optim.lr_avhubert_ft", 1e-4))
    wd = float(cfg.get("optim.weight_decay", 1e-2))

    buckets: dict[tuple[str, float, float], list[nn.Parameter]] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("visual_frontend.avhubert.") or "layer_pool" in name:
            g_name, lr = "avhubert_lora_ft", lr_hubert
        elif name.startswith("visual_frontend."):
            g_name, lr = "visual_face", lr_face
        else:
            g_name, lr = "separator", lr_sep
        eff_wd = 0.0 if _no_weight_decay(name, p) else wd
        buckets.setdefault((g_name, lr, eff_wd), []).append(p)

    groups = [
        {"params": ps, "lr": lr, "weight_decay": e_wd, "name": f"{gn}_wd{e_wd:g}"}
        for (gn, lr, e_wd), ps in buckets.items()
    ]
    return torch.optim.AdamW(groups)


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.05,
) -> torch.optim.lr_scheduler.LambdaLR:
    warm = max(1, int(warmup_steps))
    tot = max(warm + 1, int(total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warm:
            return float(step + 1) / float(warm)
        prog = min(1.0, float(step - warm) / float(tot - warm))
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)


class AVTSETrainer:
    """Production Single/Multi-GPU Trainer supporting `Large`, `Streaming`, and `AVTFGridNetV2`."""

    def __init__(
        self,
        cfg: TrainerConfig,
        model: nn.Module,
        *,
        device: torch.device,
        distributed: bool = False,
        rank: int = 0,
    ) -> None:
        self.cfg = cfg
        self.device = device
        self.distributed = distributed
        self.rank = rank
        self.out_dir = Path(str(cfg.get("experiment.output_dir", "./exp/default")))
        if self.rank == 0:
            self.out_dir.mkdir(parents=True, exist_ok=True)

        model = model.to(device)
        self.ema = ModelEMA(model, decay=float(cfg.get("optim.ema_decay", 0.999))) if rank == 0 else None
        self.optimizer = build_differential_optimizer(model, cfg)
        self.model: nn.Module = (
            DDP(model, device_ids=[device.index], find_unused_parameters=False)
            if (distributed and device.type == "cuda")
            else model
        )

        self.criterion = MultiResSilenceAwareAVTSELoss(
            stft_weight=float(cfg.get("loss.stft_weight", 0.60)),
            stft_compress_exp=float(cfg.get("loss.stft_compress_exp", 0.30)),
            over_suppress_weight=float(cfg.get("loss.over_suppress_weight", 0.35)),
            silent_weight=float(cfg.get("loss.silent_weight", 0.08)),
            silent_soft_floor=float(cfg.get("loss.silent_soft_floor", 3.1622776e-4)),
            pvad_bce_weight=float(cfg.get("loss.pvad_bce_weight", 0.25)),
            vis_rel_bce_weight=float(cfg.get("loss.vis_rel_bce_weight", 0.20)),
        ).to(device)
        self.distill_weight = float(cfg.get("visual.distill_weight", 0.25))
        self.grad_clip = float(cfg.get("optim.grad_clip_norm", 5.0))
        self.grad_accum = max(1, int(cfg.get("optim.grad_accum_steps", 1)))
        amp_str = str(cfg.get("optim.amp_dtype", "bfloat16")).lower()
        self.use_amp = device.type == "cuda" and amp_str in ("bfloat16", "bf16", "float16", "fp16")
        self.amp_dtype = torch.float16 if amp_str in ("float16", "fp16") else torch.bfloat16
        self.scaler = torch.amp.GradScaler("cuda", enabled=(self.use_amp and self.amp_dtype == torch.float16))

        self.open_thresh = float(cfg.get("inference.hysteresis_open_thresh", 0.45))
        self.close_thresh = float(cfg.get("inference.hysteresis_close_thresh", 0.25))
        self.min_hold_frames = int(cfg.get("inference.min_hold_frames_25hz", 4))
        self.global_step = 0
        self.best_composite_score = -1e9

    def train_one_step(
        self,
        batch: dict[str, torch.Tensor],
        *,
        accum_idx: int = 0,
        do_step: bool = True,
        accum_divisor: int = 1,
    ) -> dict[str, float]:
        self.model.train()
        mix = batch["mixture_audio"].to(self.device, non_blocking=True)
        tar = batch["target_audio"].to(self.device, non_blocking=True)
        vid = batch["target_video"].to(self.device, non_blocking=True)
        pvad = batch["target_pvad"].to(self.device, non_blocking=True)
        vf = batch["valid_frames_25hz"].to(self.device, non_blocking=True)
        osev = batch["occlusion_severity_25hz"].to(self.device, non_blocking=True) if "occlusion_severity_25hz" in batch else None

        if accum_idx == 0:
            self.optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
            out = self.model(mix, vid, valid_frames_25hz=vf)
            losses = self.criterion(
                out["est_audio"], tar, mix, pvad, pred_pvad_logits_25hz=out["pvad_logits_25hz"], pred_vis_rel_logits_25hz=out.get("vis_rel_logits_25hz"), occlusion_severity_25hz=osev, valid_frames_25hz=vf
            )
            total_loss = losses["loss"] + self.distill_weight * out["distill_loss"]
            scaled_loss = total_loss / float(max(1, accum_divisor))

        grad_norm = 0.0
        if self.scaler.is_enabled():
            self.scaler.scale(scaled_loss).backward()
            if do_step:
                self.scaler.unscale_(self.optimizer)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip).item())
                self.scaler.step(self.optimizer)
                self.scaler.update()
        else:
            scaled_loss.backward()
            if do_step:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip).item())
                self.optimizer.step()

        if do_step:
            if self.ema is not None:
                self.ema.update(self.model)
            self.global_step += 1

        return {
            "loss_total": round(float(total_loss.detach().item()), 4),
            "loss_active_sdr": round(float(losses["loss_active_sdr"].item()), 4),
            "loss_active_stft": round(float(losses["loss_active_stft"].item()), 4),
            "loss_over_suppress": round(float(losses["loss_over_suppress"].item()), 4),
            "loss_silent_energy": round(float(losses["loss_silent_energy"].item()), 4),
            "loss_pvad_bce": round(float(losses["loss_pvad_bce"].item()), 4),
            "loss_distill": round(float(out["distill_loss"].detach().item()), 4),
            "lip_gate_alpha": round(float(out["lip_gate_alpha_25hz"].mean().item()), 4),
            "grad_norm": round(grad_norm, 5),
        }

    @torch.no_grad()
    def validate(self, val_loader: Any, *, max_batches: int | None = None) -> dict[str, float]:
        raw_m = self.model.module if isinstance(self.model, DDP) else self.model
        ctx = self.ema.apply_to(raw_m) if self.ema is not None else contextlib.nullcontext(raw_m)
        with ctx as eval_model:
            return self._validate_impl(eval_model, val_loader, max_batches=max_batches)

    @torch.no_grad()
    def _validate_impl(self, eval_model: nn.Module, val_loader: Any, *, max_batches: int | None = None) -> dict[str, float]:
        eval_model.eval()
        agg: dict[str, list[float]] = {"val_loss": []}
        for b_idx, batch in enumerate(val_loader):
            if max_batches is not None and b_idx >= max_batches:
                break
            mix = batch["mixture_audio"].to(self.device, non_blocking=True)
            tar = batch["target_audio"].to(self.device, non_blocking=True)
            vid = batch["target_video"].to(self.device, non_blocking=True)
            pvad = batch["target_pvad"].to(self.device, non_blocking=True)
            vf = batch["valid_frames_25hz"].to(self.device, non_blocking=True)
            osev = (
                batch["occlusion_severity_25hz"].to(self.device, non_blocking=True)
                if "occlusion_severity_25hz" in batch
                else None
            )

            with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                out = eval_model(mix, vid, valid_frames_25hz=vf)
                losses = self.criterion(
                    out["est_audio"], tar, mix, pvad, pred_pvad_logits_25hz=out["pvad_logits_25hz"], pred_vis_rel_logits_25hz=out.get("vis_rel_logits_25hz"), occlusion_severity_25hz=osev, valid_frames_25hz=vf
                )
            agg["val_loss"].append(float(losses["loss"].item()))

            for i in range(mix.shape[0]):
                nf = int(vf[i].item())
                ns = nf * 640
                raw_w = out["est_audio"][i, :ns].cpu().numpy()
                pred_p = out["pvad_prob_25hz"][i, :nf].cpu().numpy()
                clamped_w = apply_causal_hysteresis_hold(
                    raw_w, pred_p, open_thresh=self.open_thresh, close_thresh=self.close_thresh, min_hold_frames=self.min_hold_frames
                )
                m = compute_4regime_episode_metrics(
                    clamped_w, tar[i, :ns].cpu().numpy(), mix[i, :ns].cpu().numpy(), pvad[i, :nf].cpu().numpy(), pred_p
                )
                for k, v in m.items():
                    if isinstance(v, (int, float)) and np.isfinite(v):
                        agg.setdefault(k, []).append(float(v))

        summary = {k: round(float(np.mean(vals)), 4) for k, vals in agg.items() if vals}
        for req_k in ("val_loss", "active_si_sdri_db", "silent_esr_db", "fer"):
            summary.setdefault(req_k, 0.0)
        summary["composite_score"] = round(
            summary["active_si_sdri_db"] + 0.12 * min(max(summary["silent_esr_db"], -20.0), 35.0) - 2.5 * summary["fer"], 4
        )
        return summary

    def save_checkpoint(self, filename: str, epoch: int, metrics: dict[str, float]) -> Path:
        raw_model = self.model.module if isinstance(self.model, DDP) else self.model
        has_ext_avh = bool(
            hasattr(raw_model, "visual_frontend")
            and raw_model.visual_frontend.avhubert is not None
            and raw_model.visual_frontend.avhubert_info.get("loaded_pretrained")
        )
        trainable_names = {n for n, p in raw_model.named_parameters() if p.requires_grad}
        if has_ext_avh:
            saved_sd = {
                k: v.cpu()
                for k, v in raw_model.state_dict().items()
                if (not k.startswith("visual_frontend.avhubert.")) or (k in trainable_names)
            }
        else:
            saved_sd = {k: v.cpu() for k, v in raw_model.state_dict().items()}

        ckpt = {
            "epoch": epoch,
            "global_step": self.global_step,
            "arch": getattr(raw_model, "arch_name", "av_tfgridnet_v2"),
            "delta_avhubert": has_ext_avh,
            "config": self.cfg.to_dict(),
            "model_state_dict": saved_sd,
            "ema_state_dict": self.ema.state_dict() if self.ema is not None else None,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "metrics": metrics,
        }
        out_p = self.out_dir / filename
        torch.save(ckpt, str(out_p))
        return out_p

    def fit(self, train_loader: Any, val_loader: Any, *, max_steps_per_epoch: int | None = None) -> dict[str, Any]:
        epochs = int(self.cfg.get("optim.epochs", 60))
        raw_steps = min(len(train_loader), max_steps_per_epoch) if max_steps_per_epoch else len(train_loader)
        opt_steps_per_ep = max(1, math.ceil(raw_steps / float(self.grad_accum)))
        scheduler = build_warmup_cosine_scheduler(
            self.optimizer,
            warmup_steps=int(self.cfg.get("optim.warmup_steps", 1000)),
            total_steps=epochs * opt_steps_per_ep,
        )

        last_val: dict[str, float] = {}
        for epoch in range(1, epochs + 1):
            if self.distributed and hasattr(train_loader.sampler, "set_epoch"):
                train_loader.sampler.set_epoch(epoch)
            t0 = time.perf_counter()
            step_losses: list[float] = []
            for s_idx, batch in enumerate(train_loader):
                if max_steps_per_epoch is not None and s_idx >= max_steps_per_epoch:
                    break
                acc_i = s_idx % self.grad_accum
                is_last = (s_idx + 1 == raw_steps)
                do_step = ((acc_i + 1) == self.grad_accum) or is_last
                div = (acc_i + 1) if (is_last and (acc_i + 1) < self.grad_accum) else self.grad_accum
                st = self.train_one_step(batch, accum_idx=acc_i, do_step=do_step, accum_divisor=div)
                if do_step:
                    scheduler.step()
                step_losses.append(st["loss_total"])

            if self.distributed:
                dist.barrier()
            if self.rank == 0:
                last_val = self.validate(val_loader)
                rec = {
                    "epoch": epoch,
                    "global_step": self.global_step,
                    "train_loss_mean": round(float(np.mean(step_losses)) if step_losses else 0.0, 4),
                    "elapsed_sec": round(time.perf_counter() - t0, 2),
                    **last_val,
                }
                with (self.out_dir / "metrics.jsonl").open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                self.save_checkpoint("latest.pt", epoch, last_val)
                if last_val["composite_score"] > self.best_composite_score:
                    self.best_composite_score = last_val["composite_score"]
                    self.save_checkpoint("best.pt", epoch, last_val)
                print(json.dumps(rec, ensure_ascii=False), flush=True)
        return last_val


def load_trained_weights(
    model: nn.Module, ckpt_path: str | Path, *, use_ema: bool = True, inference_only: bool = False
) -> dict[str, Any]:
    """Load full or delta checkpoint cleanly onto `AVRoGridNetLarge`, `CausalAVSubbandStreamNet`, or `AVTFGridNetV2`."""
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = dict(ckpt.get("model_state_dict", ckpt))
    if use_ema and ckpt.get("ema_state_dict"):
        sd.update(ckpt["ema_state_dict"])
    if inference_only:
        sd = {k: v for k, v in sd.items() if not k.startswith("visual_frontend.student_to_teacher_proj.")}
    is_delta = bool(ckpt.get("delta_avhubert", False)) or inference_only
    missing, unexpected = model.load_state_dict(sd, strict=(not is_delta))
    non_opt_missing = [
        k for k in missing if not k.startswith(("visual_frontend.avhubert.", "visual_frontend.student_to_teacher_proj."))
    ]
    non_opt_unexp = [k for k in unexpected if not k.startswith("visual_frontend.student_to_teacher_proj.")]
    if non_opt_missing or non_opt_unexp:
        raise RuntimeError(f"Checkpoint mismatch: missing={non_opt_missing[:5]}, unexpected={non_opt_unexp[:5]}")
    return ckpt
