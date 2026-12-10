"""Tests for Multi-Res CF-AVSS Loss, `.neg.npz` DataModule, Hysteresis Hold, EMA/AdamW & Profiler."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import soundfile as sf
import torch

from avtse_trainer.config import load_trainer_config
from avtse_trainer.data.curated_datamodule import build_avtse_dataloaders, load_curated_pools_from_dirs
from avtse_trainer.engine.inference import apply_causal_hysteresis_hold
from avtse_trainer.engine.profiler_and_eval import (
    compute_4regime_episode_metrics,
    compute_estoi_16k,
    profile_model_complexity_and_rtf,
)
from avtse_trainer.engine.trainer import AVTSETrainer, ModelEMA, build_differential_optimizer
from avtse_trainer.losses import MultiResSilenceAwareAVTSELoss
from avtse_trainer.models import CausalAVSubbandStreamNet


def test_multires_loss_cf_avss_over_suppression_and_silent_floor() -> None:
    loss_fn = MultiResSilenceAwareAVTSELoss()
    T_f = 10
    t = torch.linspace(0.0, 0.4, T_f * 640).unsqueeze(0)
    tar_full = 0.2 * torch.sin(2.0 * np.pi * 220.0 * t)
    pvad = torch.cat([torch.ones(1, 5), torch.zeros(1, 5)], dim=1)
    tar = tar_full * pvad.repeat_interleave(640, dim=1)
    mix = tar + 0.1 * torch.sin(2.0 * np.pi * 490.0 * t)

    # Under-estimated active speech (0.25 * tar) MUST incur higher over_suppress penalty than 1.15 * tar!
    l_under = loss_fn(0.25 * tar, tar, mix, pvad, pred_pvad_logits_25hz=torch.zeros(1, T_f))
    l_over = loss_fn(1.15 * tar, tar, mix, pvad, pred_pvad_logits_25hz=torch.zeros(1, T_f))
    assert float(l_under["loss_over_suppress"].item()) > float(l_over["loss_over_suppress"].item()) + 1e-3

    # Exact zero output on silent tail yields ~0.0 silent energy penalty, while loud leak yields > 15 dB penalty
    l_clean = loss_fn(tar, tar, mix, pvad)
    l_leak = loss_fn(mix, tar, mix, pvad)
    assert float(l_clean["loss_silent_energy"].item()) < 0.05
    assert float(l_leak["loss_silent_energy"].item()) > 15.0


def test_causal_hysteresis_min_hold_frames_bridges_short_dip() -> None:
    spf = 640
    pvad = np.array([0.8, 0.8, 0.1, 0.1, 0.8, 0.1, 0.1, 0.1, 0.1, 0.1], dtype=np.float32)
    raw = np.ones(len(pvad) * spf, dtype=np.float32)
    out_hold3 = apply_causal_hysteresis_hold(raw, pvad, open_thresh=0.5, close_thresh=0.3, min_hold_frames=3)
    out_hold0 = apply_causal_hysteresis_hold(raw, pvad, open_thresh=0.5, close_thresh=0.3, min_hold_frames=0)
    # Frames 2..3 (2-frame plosive dip) stay open under min_hold_frames=3, closed under 0; frame 9 closes!
    assert float(out_hold3[2 * spf + 10]) == 1.0 and float(out_hold0[2 * spf + 10]) == 0.0
    assert float(out_hold3[9 * spf + 10]) == 0.0


def test_curated_datamodule_neg_npz_and_separate_val_dirs(tmp_path: Path) -> None:
    tr_d = tmp_path / "tr"
    va_d = tmp_path / "va"
    tr_d.mkdir()
    va_d.mkdir()
    rng = np.random.default_rng(5)
    for idx, (folder, spk) in enumerate(((tr_d, "spkA"), (tr_d, "spkB"), (va_d, "spkC"), (va_d, "spkD"))):
        face = rng.integers(30, 220, size=(30, 112, 112, 3), dtype=np.uint8)
        sil = rng.integers(30, 220, size=(10, 112, 112, 3), dtype=np.uint8)
        np.savez_compressed(str(folder / f"c{idx}__{spk}.npz"), face_rgb=face, silent_face_rgb=sil)
        wav = (0.1 * np.sin(2.0 * np.pi * (150 + 30 * idx) * np.arange(30 * 640) / 16000.0)).astype(np.float32)
        sf.write(str(folder / f"c{idx}__{spk}.target.wav"), wav, 16000)
    # Pure silent .neg.npz without .target.wav MUST be harvested!
    np.savez_compressed(str(tr_d / "neg0__spkN.neg.npz"), silent_face_rgb=rng.integers(30, 220, size=(12, 112, 112, 3), dtype=np.uint8))

    tr_pool, va_pool, sil_pool = load_curated_pools_from_dirs([tr_d], val_curated_dirs=[va_d], allow_synthetic_fallback=False)
    assert len(tr_pool) == 2 and len(va_pool) == 2 and len(sil_pool) == 5
    assert {x.speaker_group_id for x in tr_pool}.isdisjoint({x.speaker_group_id for x in va_pool})


def test_decoupled_weight_decay_ema_ramp_and_grad_accum(tmp_path: Path) -> None:
    cfg = load_trainer_config(
        overrides=[
            f"experiment.output_dir={tmp_path}",
            "model.arch=causal_av_subband_stream",
            "visual.mode=causal_dual_student",
            "visual.face_dim=32",
            "visual.fused_dim=48",
            "separator.emb_dim=24",
            "separator.num_blocks=2",
            "separator.lstm_hidden=32",
            "data.batch_size=1",
            "data.num_workers=0",
            "data.train_episode_min_s=3.0",
            "data.train_episode_max_s=3.0",
            "data.val_episode_s=3.0",
            "data.train_epoch_length=3",
            "data.val_epoch_length=1",
            "optim.grad_accum_steps=2",
            "optim.epochs=1",
        ]
    )
    model = CausalAVSubbandStreamNet(cfg)
    opt = build_differential_optimizer(model, cfg)
    wds = {g["weight_decay"] for g in opt.param_groups}
    assert 0.0 in wds and 0.01 in wds

    ema = ModelEMA(model, decay=0.999)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    ema.update(model)
    assert ema.num_updates == 1

    tr_loader, va_loader, _ = build_avtse_dataloaders(cfg)
    trainer = AVTSETrainer(cfg, model, device=torch.device("cpu"))
    _ = trainer.fit(tr_loader, va_loader, max_steps_per_epoch=3)
    # 3 micro-steps with grad_accum_steps=2 -> exact 2 optimizer updates (step 2 + flush step 3)!
    assert trainer.global_step == 2


def test_estoi_4regime_metrics_and_hardware_profiler() -> None:
    rng = np.random.default_rng(77)
    t = np.arange(3 * 16000, dtype=np.float64) / 16000.0
    env = 0.2 + 0.8 * (0.5 * (1.0 - np.cos(2.0 * np.pi * 4.0 * t)))
    clean = (0.15 * (np.sin(2.0 * np.pi * 210.0 * t) + 0.6 * np.sin(2.0 * np.pi * 630.0 * t)) * env).astype(np.float32)
    noise = (rng.standard_normal(len(t)) * 0.15).astype(np.float32)
    assert compute_estoi_16k(clean, clean) > 0.98
    assert compute_estoi_16k(clean, noise) < 0.25

    spf = 640
    gt_pvad = np.array([1.0] * 20 + [0.0] * 20, dtype=np.float32)
    pred_pvad = np.array([0.9] * 20 + [0.05] * 20, dtype=np.float32)
    tar_ep = np.concatenate([clean[: 20 * spf], np.zeros(20 * spf, dtype=np.float32)])
    int_ep = np.concatenate([
        np.zeros(10 * spf, dtype=np.float32),
        noise[: 20 * spf],
        np.zeros(10 * spf, dtype=np.float32),
    ])
    mix_ep = tar_ep + int_ep
    est_ep = np.concatenate([clean[: 20 * spf] + 0.05 * int_ep[: 20 * spf], np.zeros(20 * spf, dtype=np.float32)])
    m4 = compute_4regime_episode_metrics(est_ep, tar_ep, mix_ep, gt_pvad, pred_pvad)
    assert m4["ss_si_sdri_db"] > 10.0 and m4["qs_esr_db"] < -50.0 and m4["pvad_auroc"] == 1.0

    cfg = load_trainer_config(
        overrides=[
            "model.arch=causal_av_subband_stream",
            "visual.mode=causal_dual_student",
            "visual.face_dim=32",
            "visual.fused_dim=48",
            "separator.emb_dim=24",
            "separator.num_blocks=2",
            "separator.lstm_hidden=32",
        ]
    )
    model = CausalAVSubbandStreamNet(cfg)
    prof = profile_model_complexity_and_rtf(model, torch.device("cpu"), duration_sec=1.0, measure_cpu_1thread=True)
    assert prof["deploy_params_m"] > 0.0 and prof["macs_g_per_sec"] > 0.0
    assert prof["causality_perturbation_max_err"] < 1e-6 and prof["streaming_step_equiv_max_err"] < 1e-5


def test_profiler_si_sdr_penalizes_all_zero_mute_estimate() -> None:
    """All-zero muted estimate on negative-SIR mixture must score < -20 dB SI-SDRi, never 0/0 = 0 dB."""
    spf = 640
    t = np.arange(30 * spf, dtype=np.float32) / 16000.0
    tar = (0.18 * np.sin(2.0 * np.pi * 210.0 * t)).astype(np.float32)
    interf = (0.32 * np.sin(2.0 * np.pi * 370.0 * t)).astype(np.float32)
    mix = tar + interf
    gt_pvad = np.ones(30, dtype=np.float32)
    pred_pvad = np.zeros(30, dtype=np.float32)
    zeros = np.zeros_like(tar)
    m4 = compute_4regime_episode_metrics(zeros, tar, mix, gt_pvad, pred_pvad)
    assert m4["ss_si_sdri_db"] < -20.0
