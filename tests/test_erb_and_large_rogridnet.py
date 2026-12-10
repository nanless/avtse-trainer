"""Unit tests for Psychoacoustic ERB Band-Split, SUPERB Layer Pool, RoPE Blocks & `AVRoGridNetLarge`."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import torch

from avtse_trainer.config import load_trainer_config
from avtse_trainer.data.curated_datamodule import build_avtse_dataloaders
from avtse_trainer.engine.inference import infer_longform_stream
from avtse_trainer.engine.trainer import AVTSETrainer, load_trained_weights
from avtse_trainer.models import (
    AVHuBERTSUPERBLayerPool,
    AVRoGridNetLarge,
    BidirectionalVerifiedSpeakerMemory,
    FeatureRMSNorm,
    PsychoacousticERBBandSplit,
    UnboundedGLUCRMHead,
    build_avtse_model,
    build_erb_band_widths,
)
from avtse_trainer.models.rope_blocks import ConvSwiGLU, RoPEMultiHeadSelfAttention


def test_erb_band_widths_exact_partition_and_bounds() -> None:
    w512 = build_erb_band_widths(512, sr=16000, n_bands=48)
    assert len(w512) == 48 and sum(w512) == 257 and min(w512) >= 1
    assert w512[0] <= w512[-1]
    w320 = build_erb_band_widths(320, sr=16000, n_bands=36)
    assert len(w320) == 36 and sum(w320) == 161 and min(w320) >= 1
    with pytest.raises(ValueError):
        build_erb_band_widths(320, n_bands=200)


def test_erb_split_and_unbounded_glu_crm_head() -> None:
    norm = FeatureRMSNorm(16)
    x = torch.randn(2, 10, 16) * 5.0
    assert norm(x).shape == (2, 10, 16)
    split = PsychoacousticERBBandSplit(n_fft=512, n_bands=48, emb_dim=32)
    head = UnboundedGLUCRMHead(n_fft=512, n_bands=48, emb_dim=32)
    spec_ri = torch.randn(2, 2, 21, 257)
    grid = split(spec_ri)
    assert grid.shape == (2, 32, 21, 48)
    crm, res = head(grid)
    assert crm.shape == (2, 2, 21, 257) and res.shape == (2, 2, 21, 257)


def test_superb_layer_pool_and_rope_swiglu_blocks() -> None:
    pool = AVHuBERTSUPERBLayerPool(num_layers=6, embed_dim=32)
    layers = [torch.randn(2, 12, 32, requires_grad=True) for _ in range(6)]
    out = pool(layers)
    out.sum().backward()
    assert out.shape == (2, 12, 32)
    assert pool.layer_logits.grad is not None
    assert torch.isclose(torch.softmax(pool.layer_logits, dim=0).sum(), torch.tensor(1.0), atol=1e-6)

    attn = RoPEMultiHeadSelfAttention(dim=32, num_heads=4)
    ffn = ConvSwiGLU(dim=32, mult=2, kernel_size=5)
    seq = torch.randn(3, 17, 32)
    assert ffn(attn(seq)).shape == (3, 17, 32)


def test_bidirectional_verified_speaker_memory_rejects_poisoning() -> None:
    torch.manual_seed(7)
    mem = BidirectionalVerifiedSpeakerMemory(mem_dim=16, open_pvad=0.65, min_vis=0.35, min_cos=0.35)
    tar = torch.ones((1, 6, 16))
    poison = -torch.ones((1, 6, 16)) * 5.0
    seq = torch.cat([tar, poison], dim=1)
    pvad = torch.cat([torch.full((1, 6), 0.90), torch.full((1, 6), 0.90)], dim=1)
    # Mouth occluded (vis_prior=0.10) on poison frames -> strictly rejected!
    vis = torch.cat([torch.full((1, 6), 0.90), torch.full((1, 6), 0.10)], dim=1)
    _, proto_clean = mem(tar, pvad[:, :6], vis[:, :6])
    _, proto_mixed = mem(seq, pvad, vis)
    assert torch.allclose(proto_clean, proto_mixed, atol=1e-5)


def test_av_rogridnet_large_factory_train_ckpt_and_ola(tmp_path: Path) -> None:
    cfg = load_trainer_config(
        overrides=[
            f"experiment.output_dir={tmp_path}",
            "model.arch=av_rogridnet_large",
            "data.batch_size=2",
            "data.num_workers=0",
            "data.train_episode_min_s=3.0",
            "data.train_episode_max_s=3.0",
            "data.val_episode_s=3.0",
            "data.train_epoch_length=2",
            "data.val_epoch_length=2",
            "visual.face_dim=32",
            "visual.fused_dim=64",
            "separator.n_erb_bands=24",
            "separator.emb_dim=24",
            "separator.num_blocks=2",
            "separator.lstm_hidden=32",
            "optim.epochs=1",
        ]
    )
    model = build_avtse_model(cfg)
    assert isinstance(model, AVRoGridNetLarge)
    tr_loader, va_loader, _ = build_avtse_dataloaders(cfg)
    trainer = AVTSETrainer(cfg, model, device=torch.device("cpu"))
    summary = trainer.fit(tr_loader, va_loader, max_steps_per_epoch=1)
    assert np.isfinite(summary["val_loss"]) and (tmp_path / "best.pt").is_file()

    reloaded = AVRoGridNetLarge(cfg)
    load_trained_weights(reloaded, tmp_path / "best.pt", use_ema=True)
    mix_6s = (np.random.default_rng(1).standard_normal(6 * 16000) * 0.03).astype(np.float32)
    vid_6s = np.random.default_rng(2).integers(30, 200, size=(6 * 25, 112, 112, 3), dtype=np.uint8)
    ola = infer_longform_stream(reloaded, mix_6s, vid_6s, device=torch.device("cpu"), window_sec=3.0, hop_sec=1.5)
    assert ola["num_chunks"] == 3 and ola["extracted_audio_16k"].shape == (6 * 16000,)

    bad_cfg = load_trainer_config(overrides=["model.arch=nonexistent_arch"])
    with pytest.raises(ValueError):
        build_avtse_model(bad_cfg)
