"""Additional Causality Boundary, State-Carryover, Empty-Guard & AMP-STFT Precision Tests."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import torch

from avtse_trainer.config import load_trainer_config
from avtse_trainer.engine.inference import infer_causal_streaming, infer_longform_stream
from avtse_trainer.engine.profiler_and_eval import compute_estoi_16k, compute_stoi_16k, count_model_macs_per_sec
from avtse_trainer.engine.trainer import load_trained_weights
from avtse_trainer.models.streaming_subband import CausalSubbandGridBlock
from avtse_trainer.models import (
    AVRoGridNetLarge,
    CausalAVSubbandStreamNet,
    DualStreamVisualFrontend,
)


def _mini_stream_cfg():
    return load_trainer_config(
        overrides=[
            "model.arch=causal_av_subband_stream",
            "visual.mode=causal_dual_student",
            "visual.face_dim=32",
            "visual.fused_dim=48",
            "separator.emb_dim=24",
            "separator.num_blocks=2",
            "separator.lstm_hidden=32",
            "separator.n_erb_bands=20",
        ]
    )


def test_causal_subband_block_multi_chunk_state_continuity() -> None:
    blk = CausalSubbandGridBlock(emb_dim=16, hidden_dim=24, vis_dim=32).eval()
    x = torch.randn(2, 16, 12, 10)
    v = torch.randn(2, 12, 32)
    y_full, _ = blk(x, v)
    st = blk.init_state(2, 10, x.device, x.dtype)
    y1, st = blk(x[:, :, :4], v[:, :4], state=st)
    y2, st = blk(x[:, :, 4:8], v[:, 4:8], state=st)
    y3, _ = blk(x[:, :, 8:12], v[:, 8:12], state=st)
    assert torch.allclose(torch.cat([y1, y2, y3], dim=2), y_full, atol=1e-5)


def test_visual_frontend_invalid_mode_raises() -> None:
    with pytest.raises(ValueError):
        DualStreamVisualFrontend(mode="unknown_mode")


def test_visual_frontend_causal_dual_student_mode_shapes() -> None:
    vf = DualStreamVisualFrontend(mode="causal_dual_student", face_dim=32, fused_dim=48).eval()
    vid = torch.rand(2, 6, 3, 112, 112)
    out = vf(vid, valid_frames_25hz=torch.tensor([6, 4]))
    assert out["visual_feat_25hz"].shape == (2, 6, 48)
    assert out["vis_prior_25hz"].shape == (2, 6)


def test_infer_empty_inputs_raise_value_error() -> None:
    m = CausalAVSubbandStreamNet(_mini_stream_cfg())
    empty_w = np.zeros(100, dtype=np.float32)
    empty_v = np.zeros((0, 112, 112, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        infer_causal_streaming(m, empty_w, empty_v, device=torch.device("cpu"))
    with pytest.raises(ValueError):
        infer_longform_stream(m, empty_w, empty_v, device=torch.device("cpu"))


def test_estoi_short_signal_returns_nan_gracefully() -> None:
    short = np.zeros(1600, dtype=np.float32)
    assert np.isnan(compute_estoi_16k(short, short))


def test_streaming_inference_only_weight_loading_strips_distill_head(tmp_path: Path) -> None:
    m = CausalAVSubbandStreamNet(_mini_stream_cfg())
    sd = m.state_dict()
    sd["visual_frontend.student_to_teacher_proj.weight"] = torch.randn(64, 48)
    sd["visual_frontend.student_to_teacher_proj.bias"] = torch.randn(64)
    ckpt = tmp_path / "distilled.pt"
    torch.save({"model_state_dict": sd}, str(ckpt))
    load_trained_weights(m, ckpt, inference_only=True)


def test_macs_counter_compares_streaming_vs_large() -> None:
    m_stream = CausalAVSubbandStreamNet(_mini_stream_cfg())
    cfg_large = load_trainer_config(
        overrides=["model.arch=av_rogridnet_large", "visual.face_dim=32", "visual.fused_dim=64", "separator.emb_dim=32", "separator.num_blocks=2", "separator.lstm_hidden=48", "separator.n_erb_bands=24"]
    )
    m_large = AVRoGridNetLarge(cfg_large)
    macs_s = count_model_macs_per_sec(m_stream, torch.device("cpu"), duration_sec=1.0)
    macs_l = count_model_macs_per_sec(m_large, torch.device("cpu"), duration_sec=1.0)
    assert 0.0 < macs_s < macs_l


def test_streaming_first_frame_perturbation_zero_leakage() -> None:
    m = CausalAVSubbandStreamNet(_mini_stream_cfg()).eval()
    mix = torch.randn(1, 6 * 640) * 0.1
    vid = torch.rand(1, 6, 3, 112, 112)
    o1 = m(mix, vid)
    mix2, vid2 = mix.clone(), vid.clone()
    mix2[:, 640:] = -9.0
    vid2[:, 1:] = 1.0
    o2 = m(mix2, vid2)
    assert torch.allclose(o1["est_audio_streaming"][:, :640], o2["est_audio_streaming"][:, :640], atol=1e-6)


def test_stoi_16k_clean_vs_noise() -> None:
    t = np.arange(3 * 16000, dtype=np.float64) / 16000.0
    env = 0.25 + 0.75 * (0.5 * (1.0 - np.cos(2.0 * np.pi * 3.5 * t)))
    clean = (0.15 * np.sin(2.0 * np.pi * 240.0 * t) * env).astype(np.float32)
    noise = (np.random.default_rng(3).standard_normal(len(t)) * 0.2).astype(np.float32)
    assert compute_stoi_16k(clean, clean) > 0.98 and compute_stoi_16k(clean, noise) < 0.35
