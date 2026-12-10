"""Unified CLI entrypoints for `avtse-trainer`: `avtse-train`, `avtse-eval`, `avtse-infer`, `avtse-benchmark`, `avtse-export-onnx`, `avtse-trainer-verify`."""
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
from avtse_trainer.engine.inference import (
    extract_target_from_video_file,
    infer_causal_streaming,
    infer_longform_stream,
)
from avtse_trainer.engine.onnx_export import export_and_verify_avtse_onnx
from avtse_trainer.engine.profiler_and_eval import (
    evaluate_model_full_benchmark,
    evaluate_post_lock_occlusion_matrix,
    profile_model_complexity_and_rtf,
)
from avtse_trainer.engine.trainer import AVTSETrainer, load_trained_weights
from avtse_trainer.models.factory import build_avtse_model
from avtse_trainer.models.streaming_subband import CausalAVSubbandStreamNet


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
    ap = argparse.ArgumentParser(description="Train Large Offline or Causal Streaming AV-TSE Model")
    ap.add_argument("--config", default=None, help="Path to YAML config (e.g. configs/large_a800.yaml)")
    ap.add_argument("--set", action="append", default=[], help="Override dotted keys: key.sub=val")
    ap.add_argument("--max-steps-per-epoch", type=int, default=None)
    args = ap.parse_args()

    distributed, rank, world_size, device = _init_dist_if_launched()
    cfg = load_trainer_config(args.config, overrides=args.set)
    torch.manual_seed(int(cfg.get("experiment.seed", 2026)) + rank)

    train_loader, val_loader, pool_stats = build_avtse_dataloaders(
        cfg, distributed=distributed, rank=rank, world_size=world_size
    )
    model = build_avtse_model(cfg)
    if rank == 0:
        total_p = sum(p.numel() for p in model.parameters())
        train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(
            json.dumps(
                {
                    "status": "starting_training",
                    "arch": getattr(model, "arch_name", cfg.get("model.arch", "av_tfgridnet_v2")),
                    "world_size": world_size,
                    "device": str(device),
                    "visual_mode": cfg.get("visual.mode"),
                    "avhubert_info": model.visual_frontend.avhubert_info,
                    "deploy_or_total_params_M": round(total_p / 1e6, 4),
                    "trainable_params_M": round(train_p / 1e6, 4),
                    "pool_stats": pool_stats,
                },
                indent=2,
                ensure_ascii=False,
            ),
            flush=True,
        )

    trainer = AVTSETrainer(cfg, model, device=device, distributed=distributed, rank=rank)
    trainer.fit(train_loader, val_loader, max_steps_per_epoch=args.max_steps_per_epoch)
    if distributed:
        dist.destroy_process_group()


def main_eval() -> None:
    ap = argparse.ArgumentParser(description="Evaluate an AV-TSE checkpoint on 4-regime episodes")
    ap.add_argument("--config", default=None)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--max-batches", type=int, default=20)
    ap.add_argument("--set", action="append", default=[])
    args = ap.parse_args()

    cfg = load_trainer_config(args.config, overrides=args.set)
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    model = build_avtse_model(cfg)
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
    ap.add_argument("--video", required=True)
    ap.add_argument("--audio", default=None)
    ap.add_argument("--out-wav", required=True)
    ap.add_argument("--face-x", type=float, default=None)
    ap.add_argument("--face-y", type=float, default=None)
    args = ap.parse_args()

    cfg = load_trainer_config(args.config)
    if cfg.get("visual.mode") == "causal_dual_student":
        cfg.set_dotted("visual.avhubert_ckpt_path", "")
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    model = build_avtse_model(cfg).to(device)
    if args.checkpoint and Path(args.checkpoint).is_file():
        load_trained_weights(model, args.checkpoint, use_ema=True, inference_only=True)

    anchor = (args.face_x, args.face_y) if (args.face_x is not None and args.face_y is not None) else None
    receipt = extract_target_from_video_file(
        model, cfg, args.video, args.out_wav, device=device, audio_path=args.audio, anchor_xy_norm=anchor
    )
    print(json.dumps(receipt, indent=2, ensure_ascii=False))


def main_benchmark() -> None:
    """Full reproducible 4-regime + 3x3 Post-Lock Occlusion + DNSMOS + ReDimNet2 + Latency/RTF/Causality benchmark."""
    ap = argparse.ArgumentParser(description="Run full acoustic + occlusion + hardware benchmark on held-out episodes")
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--max-batches", type=int, default=40)
    ap.add_argument("--occlusion-batches", type=int, default=12)
    ap.add_argument("--no-occlusion-eval", action="store_true")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--dnsmos-primary", default="/root/code/github_repos/DNS-Challenge/DNSMOS/DNSMOS/sig_bak_ovr.onnx")
    ap.add_argument("--dnsmos-p808", default="/root/code/github_repos/DNS-Challenge/DNSMOS/DNSMOS/model_v8.onnx")
    ap.add_argument("--redimnet-onnx", default="/root/group-shared/voiceprint/annotation_v2_20261125/models_v80/redimnet2-plus-onnx/speaker/redimnet2_plus_fp32.onnx")
    ap.add_argument("--set", action="append", default=[])
    args = ap.parse_args()

    cfg = load_trainer_config(args.config, overrides=args.set)
    if cfg.get("visual.mode") == "causal_dual_student":
        cfg.set_dotted("visual.avhubert_ckpt_path", "")
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    model = build_avtse_model(cfg).to(device)
    ckpt_meta = {}
    if args.checkpoint and Path(args.checkpoint).is_file():
        loaded = load_trained_weights(model, args.checkpoint, use_ema=True, inference_only=True)
        ckpt_meta = {"epoch": loaded.get("epoch"), "global_step": loaded.get("global_step")}

    _, val_loader, pool_stats = build_avtse_dataloaders(cfg, allow_synthetic_fallback=False)
    hw = profile_model_complexity_and_rtf(model, device, duration_sec=4.0, measure_cpu_1thread=True)
    open_th = float(cfg.get("inference.hysteresis_open_thresh", 0.30))
    close_th = float(cfg.get("inference.hysteresis_close_thresh", 0.14))
    hold_f = int(cfg.get("inference.min_hold_frames_25hz", 6))
    ac = evaluate_model_full_benchmark(
        model,
        val_loader,
        device,
        max_batches=args.max_batches,
        open_thresh=open_th,
        close_thresh=close_th,
        min_hold_frames=hold_f,
        dnsmos_primary_onnx=args.dnsmos_primary,
        dnsmos_p808_onnx=args.dnsmos_p808,
        redimnet_onnx=args.redimnet_onnx,
    )
    occ = None
    if not args.no_occlusion_eval:
        occ = evaluate_post_lock_occlusion_matrix(
            model,
            val_loader,
            device,
            max_batches=args.occlusion_batches,
            open_thresh=open_th,
            close_thresh=close_th,
            min_hold_frames=hold_f,
        )
    report = {
        "checkpoint": args.checkpoint,
        "checkpoint_meta": ckpt_meta,
        "pool_stats": pool_stats,
        "hardware": hw,
        "metrics": ac,
        "occlusion_3x3_benchmark": occ,
    }
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


def main_export_onnx() -> None:
    """Export pure real-valued (`opset 17`, zero Complex64/DFT) ONNX graph & verify ORT parity."""
    ap = argparse.ArgumentParser(description="Export AV-TSE model to pure real-valued opset-17 ONNX & verify with ORT")
    ap.add_argument("--config", required=True, help="Path to YAML config (e.g. configs/streaming_a800.yaml)")
    ap.add_argument("--checkpoint", default=None, help="Optional trained .pt checkpoint")
    ap.add_argument("--out-onnx", required=True, help="Destination .onnx file path")
    ap.add_argument(
        "--mode",
        default="auto",
        choices=("auto", "streaming_step_40ms", "streaming_batch", "offline_window"),
    )
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--verify-steps", type=int, default=25)
    ap.add_argument("--set", action="append", default=[])
    args = ap.parse_args()

    cfg = load_trainer_config(args.config, overrides=args.set)
    if cfg.get("visual.mode") == "causal_dual_student":
        cfg.set_dotted("visual.avhubert_ckpt_path", "")
    model = build_avtse_model(cfg).cpu().eval()
    if args.checkpoint and Path(args.checkpoint).is_file():
        load_trained_weights(model, args.checkpoint, use_ema=True, inference_only=True)

    receipt = export_and_verify_avtse_onnx(
        model,
        args.out_onnx,
        mode=args.mode,
        opset_version=args.opset,
        verify_steps=args.verify_steps,
    )
    print(json.dumps(receipt, indent=2, ensure_ascii=False), flush=True)


def main_verify() -> None:
    """End-to-end GPU smoke verification for Large (OLA) or Streaming (40ms step) AV-TSE models."""
    ap = argparse.ArgumentParser(description="Verify AV-TSE model + training step + OLA/Streaming inference")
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
    model = build_avtse_model(cfg)
    total_p = sum(p.numel() for p in model.parameters())
    train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)

    trainer = AVTSETrainer(cfg, model, device=device)
    step_metrics = trainer.train_one_step(next(iter(train_loader)))
    val_metrics = trainer.validate(val_loader, max_batches=1)

    rng = np.random.default_rng(7)
    long_mix = (rng.standard_normal(12 * 16000) * 0.05).astype(np.float32)
    long_vid = rng.integers(30, 220, size=(12 * 25, 112, 112, 3), dtype=np.uint8)
    if isinstance(model, CausalAVSubbandStreamNet):
        inf_res = infer_causal_streaming(model.to(device), long_mix, long_vid, device=device)
    else:
        inf_res = infer_longform_stream(model.to(device), long_mix, long_vid, device=device, window_sec=6.0, hop_sec=3.0)

    print(
        json.dumps(
            {
                "device": str(device),
                "arch": getattr(model, "arch_name", "av_tfgridnet_v2"),
                "visual_mode": cfg.get("visual.mode"),
                "total_params_M": round(total_p / 1e6, 4),
                "trainable_params_M": round(train_p / 1e6, 4),
                "pool_stats": pool_stats,
                "train_step": step_metrics,
                "val_step": val_metrics,
                "inference_12s": {
                    "duration_sec": inf_res["duration_sec"],
                    "num_chunks": inf_res["num_chunks"],
                    "output_samples": int(len(inf_res["extracted_audio_16k"])),
                },
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main_train()

