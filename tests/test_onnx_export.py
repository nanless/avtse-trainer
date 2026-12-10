"""Unit & ORT equivalence tests for pure real-valued (`opset 17`) ONNX exporter."""
from __future__ import annotations

from pathlib import Path

from avtse_trainer.config import TrainerConfig
from avtse_trainer.engine.onnx_export import export_and_verify_avtse_onnx
from avtse_trainer.models.factory import build_avtse_model


def _mini_streaming_cfg() -> TrainerConfig:
    return TrainerConfig(
        {
            "model": {"arch": "causal_av_subband_stream"},
            "visual": {"mode": "causal_dual_student", "avhubert_ckpt_path": "", "face_dim": 64, "fused_dim": 96},
            "separator": {"n_fft": 320, "hop_length": 160, "n_erb_bands": 18, "emb_dim": 32, "num_blocks": 2, "lstm_hidden": 64},
        }
    )


def _mini_large_cfg() -> TrainerConfig:
    return TrainerConfig(
        {
            "model": {"arch": "av_rogridnet_large"},
            "visual": {"mode": "distilled_fullface_student", "avhubert_ckpt_path": "", "face_dim": 64, "fused_dim": 96},
            "separator": {"n_fft": 512, "hop_length": 160, "win_length": 400, "n_erb_bands": 24, "emb_dim": 32, "num_blocks": 2, "lstm_hidden": 64, "attn_heads": 2},
        }
    )


def test_streaming_step_40ms_onnx_zero_complex_and_25step_ort_rollout(tmp_path: Path) -> None:
    model = build_avtse_model(_mini_streaming_cfg())
    out_onnx = tmp_path / "stream_step40ms.onnx"
    rec = export_and_verify_avtse_onnx(model, out_onnx, mode="streaming_step_40ms", opset_version=17, verify_steps=25)
    assert out_onnx.is_file()
    assert rec["zero_complex_tensors"] is True
    assert rec["zero_dft_ops"] is True
    assert rec["opset_version"] == 17
    assert rec["ort_max_abs_wav_err"] < 5e-5


def test_streaming_batch_and_large_offline_real_onnx_export(tmp_path: Path) -> None:
    m_stream = build_avtse_model(_mini_streaming_cfg())
    rec_sb = export_and_verify_avtse_onnx(m_stream, tmp_path / "stream_batch.onnx", mode="streaming_batch", verify_steps=12)
    assert rec_sb["zero_complex_tensors"] is True
    assert rec_sb["zero_dft_ops"] is True
    assert rec_sb["ort_max_abs_wav_err"] < 5e-5

    m_large = build_avtse_model(_mini_large_cfg())
    rec_lg = export_and_verify_avtse_onnx(m_large, tmp_path / "large_offline.onnx", mode="offline_window", verify_steps=12)
    assert rec_lg["zero_complex_tensors"] is True
    assert rec_lg["zero_dft_ops"] is True
    assert rec_lg["ort_max_abs_wav_err"] < 5e-4
