"""Unified CLI entrypoints for `avtse-trainer`: `avtse-train`, `avtse-eval`, `avtse-infer`, `avtse-trainer-verify`."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from avtse_trainer.config import load_trainer_config
from avtse_trainer.data.curated_datamodule import build_avtse_dataloaders
from avtse_trainer.engine.inference import extract_target_from_video_file, infer_longform_stream
from avtse_trainer.engine.trainer import AVTSETrainer, load_trained_weights
from avtse_trainer.models.tfgridnet_avtse import AVTFGridNetV2


def _init_dist_if_launched() -> tuple[bool, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        world_size = int(os.environ["WORLD_SIZE"])
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            dist.init_process_group(backend="nccl")
            return True, rank, world_size, torch.device("cuda", local_rank)
        dist.init_process_group(backend="gloo")
        return True, rank, world_size, torch.device("cpu")
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    return False, 0, 1, device


def main_train() -> None:
    ap = argparse.ArgumentParser(description="Train AVTFGridNetV2 (Single-GPU or DDP via torchrun)")
    ap.add_argument("--config", default=None, help="Path to YAML config (e.g. configs/dev_a800_2gpus.yaml)")
    ap.add_argument("--set", action="append", default=[], help="Override dotted keys: key.sub=val")
    ap.add_argument("--max-steps-per-epoch", type=int, default=None)
    args = ap.parse_args()

    distributed, rank, world_size, device = _init_dist_if_launched()
    cfg = load_trainer_config(args.config, overrides=args.set)
    torch.manual_seed(int(cfg.get("experiment.seed", 2026)) + rank)

    train_loader, val_loader, pool_stats = build_avtse_dataloaders(
        cfg, distributed=distributed, rank=rank, world_size=world_size
    )
    model = AVTFGridNetV2(cfg)
    if rank == 0:
        total_p = sum(p.numel() for p in model.parameters())
        train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(
            json.dumps(
                {
                    "status": "starting_training",
                    "world_size": world_size,
                    "device": str(device),
                    "visual_mode": cfg.get("visual.mode"),
                    "avhubert_info": model.visual_frontend.avhubert_info,
                    "total_params_M": round(total_p / 1e6, 3),
                    "trainable_params_M": round(train_p / 1e6, 3),
                    "pool_stats": pool_stats,
                },
                indent=2,
                ensure_ascii=False,
            )
        )

    trainer = AVTSETrainer(cfg, model, device=device, distributed=distributed, rank=rank)
    trainer.fit(train_loader, val_loader, max_steps_per_epoch=args.max_steps_per_epoch)
    if distributed:
        dist.destroy_process_group()


def main_eval() -> None:
    ap = argparse.ArgumentParser(description="Evaluate an AVTFGridNetV2 checkpoint on 4-state episodes")
    ap.add_argument("--config", default=None)
    ap.add_argument("--checkpoint", default=None, help="Optional .pt checkpoint saved by AVTSETrainer")
    ap.add_argument("--max-batches", type=int, default=20)
    ap.add_argument("--set", action="append", default=[])
    args = ap.parse_args()

    cfg = load_trainer_config(args.config, overrides=args.set)
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    model = AVTFGridNetV2(cfg)
    if args.checkpoint and Path(args.checkpoint).is_file():
        load_trained_weights(model, args.checkpoint, use_ema=True)

    _, val_loader, _ = build_avtse_dataloaders(cfg)
    trainer = AVTSETrainer(cfg, model, device=device)
    metrics = trainer.validate(val_loader, max_batches=args.max_batches)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


def main_infer() -> None:
    ap = argparse.ArgumentParser(description="Extract target speaker pure voice from a long video")
    ap.add_argument("--config", default=None)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--video", required=True, help="Input MP4/MKV video file")
    ap.add_argument("--audio", default=None, help="Optional separate WAV file")
    ap.add_argument("--out-wav", required=True, help="Output 16kHz target vocal WAV")
    ap.add_argument("--face-x", type=float, default=None, help="Optional normalized target face_x in [0,1]")
    ap.add_argument("--face-y", type=float, default=None, help="Optional normalized target face_y in [0,1]")
    args = ap.parse_args()

    cfg = load_trainer_config(args.config)
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    model = AVTFGridNetV2(cfg).to(device)
    if args.checkpoint and Path(args.checkpoint).is_file():
        load_trained_weights(model, args.checkpoint, use_ema=True)

    anchor = (args.face_x, args.face_y) if (args.face_x is not None and args.face_y is not None) else None
    receipt = extract_target_from_video_file(
        model,
        cfg,
        args.video,
        args.out_wav,
        device=device,
        audio_path=args.audio,
        anchor_xy_norm=anchor,
    )
    print(json.dumps(receipt, indent=2, ensure_ascii=False))


def main_verify() -> None:
    """End-to-end GPU smoke verification: real AV-HuBERT `.pt` loading + training step + OLA inference."""
    ap = argparse.ArgumentParser(description="Verify AVTFGridNetV2 + Native AV-HuBERT + OLA Inference on GPU")
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", action="append", default=[])
    args = ap.parse_args()

    cfg = load_trainer_config(args.config, overrides=args.set)
    cfg.set_dotted("data.num_workers", 0)
    cfg.set_dotted("data.batch_size", 2)
    cfg.set_dotted("data.train_episode_min_s", 8.0)
    cfg.set_dotted("data.train_episode_max_s", 8.0)
    cfg.set_dotted("data.val_episode_s", 8.0)

    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    train_loader, val_loader, pool_stats = build_avtse_dataloaders(cfg)

    model = AVTFGridNetV2(cfg)
    total_p = sum(p.numel() for p in model.parameters())
    train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)

    trainer = AVTSETrainer(cfg, model, device=device)
    batch = next(iter(train_loader))
    step_metrics = trainer.train_one_step(batch)
    val_metrics = trainer.validate(val_loader, max_batches=1)

    # Verify 20.0s multi-chunk Overlap-Add sliding-window inference (window=8s, hop=4s -> 4 chunks)
    rng = np.random.default_rng(7)
    long_mix = (rng.standard_normal(20 * 16000) * 0.05).astype(np.float32)
    long_vid = rng.integers(30, 220, size=(20 * 25, 112, 112, 3), dtype=np.uint8)
    ola_res = infer_longform_stream(
        model.to(device),
        long_mix,
        long_vid,
        device=device,
        window_sec=8.0,
        hop_sec=4.0,
    )

    report = {
        "device": str(device),
        "visual_mode": cfg.get("visual.mode"),
        "avhubert_info": model.visual_frontend.avhubert_info,
        "total_params_M": round(total_p / 1e6, 3),
        "trainable_params_M": round(train_p / 1e6, 3),
        "pool_stats": pool_stats,
        "train_step": step_metrics,
        "val_step": val_metrics,
        "ola_inference_20s": {
            "duration_sec": ola_res["duration_sec"],
            "num_chunks": ola_res["num_chunks"],
            "output_samples": int(len(ola_res["extracted_audio_16k"])),
            "clamped_zero_sample_ratio": ola_res["clamped_zero_sample_ratio"],
        },
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
