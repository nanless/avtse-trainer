"""Regression tests for post-lock lip occlusion graceful degradation & 3x3 occlusion benchmark."""
from __future__ import annotations

import numpy as np
import torch

from avtse_trainer.config import TrainerConfig
from avtse_trainer.engine.profiler_and_eval import evaluate_post_lock_occlusion_matrix
from avtse_trainer.losses.multires_silence_loss import MultiResSilenceAwareAVTSELoss
from avtse_trainer.models.factory import build_avtse_model


def _build_stream_and_large():
    c_stream = TrainerConfig(
        {
            "model": {"arch": "causal_av_subband_stream"},
            "visual": {"mode": "causal_dual_student", "avhubert_ckpt_path": "", "face_dim": 64, "fused_dim": 96},
            "separator": {"n_fft": 320, "hop_length": 160, "n_erb_bands": 18, "emb_dim": 32, "num_blocks": 2, "lstm_hidden": 64},
        }
    )
    c_large = TrainerConfig(
        {
            "model": {"arch": "av_rogridnet_large"},
            "visual": {"mode": "distilled_fullface_student", "avhubert_ckpt_path": "", "face_dim": 64, "fused_dim": 96},
            "separator": {"n_fft": 512, "hop_length": 160, "win_length": 400, "n_erb_bands": 24, "emb_dim": 32, "num_blocks": 2, "lstm_hidden": 64, "attn_heads": 2},
        }
    )
    return build_avtse_model(c_stream), build_avtse_model(c_large)


def test_post_lock_occlusion_memory_freeze_causality_and_loss() -> None:
    m_stream, m_large = _build_stream_and_large()
    m_stream.eval()
    m_large.eval()

    T_f = 40  # 1.6s
    mix = torch.randn((1, T_f * 640), dtype=torch.float32) * 0.08
    vid = torch.rand((1, T_f, 3, 112, 112), dtype=torch.float32) * 0.8 + 0.1
    # Lock on first 15 frames -> full visual dropout on frames [15:40]
    vid[:, 15:] = 0

    with torch.no_grad():
        out_b = m_stream(mix, vid)
        st = m_stream.init_streaming_state(1, device=torch.device("cpu"))
        chunks = []
        mem_at_14 = None
        for t in range(T_f):
            so, st = m_stream.step_40ms(mix[:, t * 640 : (t + 1) * 640], vid[:, t : t + 1], st)
            chunks.append(so["est_audio_chunk_640"])
            if t == 14:
                mem_at_14 = (st.mem_state[0].clone(), st.mem_state[1].clone())
        # During frames 15..39 (c_vis == 0.0 < 0.40), speaker memory MUST remain 100% frozen!
        assert mem_at_14 is not None
        assert torch.allclose(st.mem_state[0], mem_at_14[0], atol=0.0)
        assert torch.allclose(st.mem_state[1], mem_at_14[1], atol=0.0)
        step_wav = torch.cat(chunks, dim=-1)
        assert float((step_wav - out_b["est_audio_streaming"]).abs().max().item()) < 1e-6

        out_l = m_large(mix, vid)
        assert torch.isfinite(out_l["est_audio"]).all()

    # Verify supervised vis_rel_logits_25hz gradient flow against occlusion_severity_25hz
    m_stream.train()
    crit = MultiResSilenceAwareAVTSELoss(vis_rel_bce_weight=0.25)
    out_tr = m_stream(mix, vid)
    osev = torch.zeros((1, T_f), dtype=torch.float32)
    osev[:, 15:] = 1.0
    pvad = torch.ones((1, T_f), dtype=torch.float32)
    vf = torch.tensor([T_f], dtype=torch.long)
    losses = crit(
        out_tr["est_audio"],
        mix * 0.5,
        mix,
        pvad,
        pred_pvad_logits_25hz=out_tr["pvad_logits_25hz"],
        pred_vis_rel_logits_25hz=out_tr["vis_rel_logits_25hz"],
        occlusion_severity_25hz=osev,
        valid_frames_25hz=vf,
    )
    assert float(losses["loss_vis_rel_bce"].item()) > 0.0
    losses["loss"].backward()


def test_evaluate_post_lock_occlusion_3x3_matrix() -> None:
    m_stream, _ = _build_stream_and_large()
    T_f = 210  # 8.4s -> covers 2.0s lock + 0-2s, 2-5s, and >5s (5.0-6.4s) post-lock horizons!
    t = np.arange(T_f * 640, dtype=np.float32) / 16000.0
    tar = (0.15 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    mix = tar + (0.06 * np.sin(2.0 * np.pi * 610.0 * t)).astype(np.float32)
    loader = [
        {
            "mixture_audio": torch.from_numpy(mix).unsqueeze(0),
            "target_audio": torch.from_numpy(tar).unsqueeze(0),
            "target_video": torch.rand((1, T_f, 3, 112, 112), dtype=torch.float32) * 0.8 + 0.1,
            "target_pvad": torch.ones((1, T_f), dtype=torch.float32),
            "valid_frames_25hz": torch.tensor([T_f], dtype=torch.long),
        }
    ]
    res = evaluate_post_lock_occlusion_matrix(m_stream, loader, torch.device("cpu"), lock_duration_sec=2.0)
    mat = res["matrix_3x3"]
    for ot in ("full_occlusion", "half_occlusion", "turn_away"):
        for bk in ("0_2s", "2_5s", "gt_5s"):
            cell = mat[ot][bk]
            assert cell["num_episodes"] == 1
            assert cell["unoccluded_si_sdri_db"] is not None
            assert cell["occluded_si_sdri_db"] is not None
            assert cell["si_sdri_retention_pct"] is not None
