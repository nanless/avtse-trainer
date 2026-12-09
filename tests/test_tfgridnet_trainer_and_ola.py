"""Unit tests for `AVTFGridNetV2`, `AnchoredSpeakerMemoryBank`, `AVTSETrainer`, and Overlap-Add Inference."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from avtse_trainer.config import load_trainer_config
from avtse_trainer.data.curated_datamodule import build_avtse_dataloaders
from avtse_trainer.engine.inference import infer_longform_stream
from avtse_trainer.engine.trainer import AVTSETrainer
from avtse_trainer.models.tfgridnet_avtse import AVTFGridNetV2, AnchoredSpeakerMemoryBank


def test_anchored_speaker_memory_freezes_on_low_pvad() -> None:
    torch.manual_seed(42)
    bank = AnchoredSpeakerMemoryBank(32, momentum=0.80, open_pvad=0.65)
    # Frames 0..4: target speaking (pVAD = 0.90) with constant feature v_target
    # Frames 5..14: target silent, loud interferer speaking (pVAD = 0.10) with orthogonal v_interferer
    v_tar = torch.ones((1, 5, 32))
    v_int = -torch.ones((1, 10, 32)) * 3.0
    seq = torch.cat([v_tar, v_int], dim=1)
    pvad = torch.cat([torch.full((1, 5), 0.90), torch.full((1, 10), 0.10)], dim=1)

    _, mem_after_5 = bank(v_tar, pvad[:, :5])
    _, mem_after_15 = bank(seq, pvad)
    # Memory MUST remain 100% frozen across the 10 silent/interferer frames!
    assert torch.allclose(mem_after_5, mem_after_15, atol=1e-6)


def test_avtfgridnet_v2_train_validate_and_ola_inference(tmp_path: Path) -> None:
    cfg = load_trainer_config(
        overrides=[
            f"experiment.output_dir={tmp_path}",
            "data.batch_size=2",
            "data.num_workers=0",
            "data.train_episode_min_s=4.0",
            "data.train_episode_max_s=4.0",
            "data.val_episode_s=4.0",
            "data.train_epoch_length=4",
            "data.val_epoch_length=2",
            "visual.mode=dual_avhubert_face",
            "visual.face_dim=64",
            "visual.fused_dim=96",
            "separator.emb_dim=32",
            "separator.num_blocks=2",
            "separator.lstm_hidden=64",
            "optim.epochs=1",
        ]
    )
    train_loader, val_loader, stats = build_avtse_dataloaders(cfg)
    assert stats["train_clean_clips"] >= 2

    model = AVTFGridNetV2(cfg)
    trainer = AVTSETrainer(cfg, model, device=torch.device("cpu"))
    val_summary = trainer.fit(train_loader, val_loader, max_steps_per_epoch=2)
    assert (tmp_path / "latest.pt").is_file()
    assert (tmp_path / "best.pt").is_file()
    assert np.isfinite(val_summary["val_loss"])

    # Verify multi-window Overlap-Add long-stream inference (10s clip with 4s window / 2s hop -> 4 chunks)
    rng = np.random.default_rng(123)
    mix_10s = (rng.standard_normal(10 * 16000) * 0.04).astype(np.float32)
    vid_10s = rng.integers(40, 200, size=(10 * 25, 112, 112, 3), dtype=np.uint8)
    ola = infer_longform_stream(
        model,
        mix_10s,
        vid_10s,
        device=torch.device("cpu"),
        window_sec=4.0,
        hop_sec=2.0,
    )
    assert ola["num_chunks"] == 4
    assert ola["extracted_audio_16k"].shape == (10 * 16000,)
