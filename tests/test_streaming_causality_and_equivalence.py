"""Strict Causality Perturbation, WOLA Reconstruction & 40ms Stateful Equivalence Tests (`Streaming`)."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import torch

from avtse_trainer.config import load_trainer_config
from avtse_trainer.engine.inference import infer_causal_streaming
from avtse_trainer.models import (
    CausalAVSubbandStreamNet,
    CausalDualFaceLipStudent,
    CausalPinnedSpeakerMemory,
    CausalWOLASTFT,
    NativeAVHuBERTVisualEncoder,
)


def test_causal_wola_perfect_reconstruction_and_step_equivalence() -> None:
    torch.manual_seed(11)
    wola = CausalWOLASTFT(n_fft=320, hop_length=160)
    with pytest.raises(ValueError):
        CausalWOLASTFT(n_fft=512, hop_length=160)

    T_f = 10
    wav = torch.randn(2, T_f * 640) * 0.25
    spec = wola.analyze_batch(wav)
    assert spec.shape == (2, T_f * 4, 161)
    aligned, delayed = wola.synthesize_batch(spec)
    # Interior samples (0 .. N - 160) achieve machine-precision (>130 dB SNR) WOLA unity reconstruction!
    assert torch.allclose(aligned[:, :-160], wav[:, :-160], atol=1e-6)

    ana_c, syn_c = wola.init_caches(2, wav.device)
    step_chunks: list[torch.Tensor] = []
    for m in range(T_f):
        sp4, ana_c = wola.analyze_step(wav[:, m * 640 : (m + 1) * 640], ana_c)
        assert torch.allclose(sp4, spec[:, m * 4 : (m + 1) * 4], atol=1e-6)
        w4, syn_c = wola.synthesize_step(sp4, syn_c)
        step_chunks.append(w4)
    assert torch.allclose(torch.cat(step_chunks, dim=-1), delayed, atol=1e-6)


def test_causal_visual_student_zero_future_leakage_and_step_equivalence() -> None:
    torch.manual_seed(22)
    student = CausalDualFaceLipStudent(stem_dim=32, fused_dim=48).eval()
    vid = torch.rand(2, 12, 3, 112, 112)
    out_a = student(vid)

    # Perturb frames 6..11 -> frames 0..5 MUST have 0.0 difference!
    vid_p = vid.clone()
    vid_p[:, 6:] = torch.rand_like(vid_p[:, 6:])
    out_b = student(vid_p)
    assert (out_a["visual_feat_25hz"][:, :6] - out_b["visual_feat_25hz"][:, :6]).abs().max().item() < 1e-6
    assert (out_a["visual_pvad_logits_25hz"][:, :6] - out_b["visual_pvad_logits_25hz"][:, :6]).abs().max().item() < 1e-6

    caches = student.init_caches(2, vid.device, vid.dtype)
    step_feats: list[torch.Tensor] = []
    for t in range(12):
        so, caches = student.forward_step(vid[:, t : t + 1], caches)
        step_feats.append(so["visual_feat_25hz"])
    assert torch.allclose(torch.cat(step_feats, dim=1), out_a["visual_feat_25hz"], atol=1e-5)


def test_causal_pinned_speaker_memory_tri_gate_freezes_on_interferer_and_occlusion() -> None:
    torch.manual_seed(33)
    mem = CausalPinnedSpeakerMemory(mem_dim=16, momentum=0.80, open_pvad=0.65, min_vis=0.35, min_cos=0.30)
    # Identity projection to inspect exact tri-gate behavior
    with torch.no_grad():
        mem.proj_in.weight.copy_(torch.eye(16))
        mem.proj_in.bias.zero_()
    tar = torch.ones((1, 3, 16))
    bad_pvad = torch.randn(1, 3, 16)
    bad_vis = torch.randn(1, 3, 16)
    bad_cos = -torch.ones((1, 3, 16))  # cos = -1.0 < 0.30 -> rejected even if pVAD=0.95 & vis=0.95!

    _, p_init, _ = mem(tar, torch.full((1, 3), 0.90), torch.full((1, 3), 0.90))
    seq = torch.cat([tar, bad_pvad, bad_vis, bad_cos], dim=1)
    pv = torch.cat([torch.full((1, 3), 0.90), torch.full((1, 3), 0.15), torch.full((1, 3), 0.95), torch.full((1, 3), 0.95)], dim=1)
    vs = torch.cat([torch.full((1, 3), 0.90), torch.full((1, 3), 0.90), torch.full((1, 3), 0.10), torch.full((1, 3), 0.95)], dim=1)
    _, p_after, _ = mem(seq, pv, vs)
    assert torch.allclose(p_init, p_after, atol=1e-6)


def test_streaming_model_perturbation_zero_future_leakage_and_step_40ms_equiv() -> None:
    torch.manual_seed(44)
    cfg = load_trainer_config(
        overrides=[
            "model.arch=causal_av_subband_stream",
            "visual.mode=causal_dual_student",
            "visual.face_dim=32",
            "visual.fused_dim=48",
            "separator.n_fft=320",
            "separator.hop_length=160",
            "separator.n_erb_bands=24",
            "separator.emb_dim=24",
            "separator.num_blocks=2",
            "separator.lstm_hidden=32",
        ]
    )
    model = CausalAVSubbandStreamNet(cfg).eval()
    lat = model.latency_report()
    assert lat["wola_delay_ms"] == 10.0 and lat["bimodal_chunk_latency_ms"] == 50.0

    T_f = 16
    m0 = 8
    mix = torch.randn(1, T_f * 640) * 0.1
    vid = torch.rand(1, T_f, 3, 112, 112)
    out_orig = model(mix, vid)

    # 1. Perturb future audio & video from frame m0 onward -> 0.0 future leakage!
    mix_p = mix.clone()
    vid_p = vid.clone()
    mix_p[:, m0 * 640 :] = torch.randn_like(mix_p[:, m0 * 640 :]) * 2.0
    vid_p[:, m0:] = torch.rand_like(vid_p[:, m0:])
    out_pert = model(mix_p, vid_p)

    assert (out_orig["est_audio_streaming"][:, : m0 * 640] - out_pert["est_audio_streaming"][:, : m0 * 640]).abs().max().item() < 1e-6
    assert (out_orig["est_audio"][:, : m0 * 640 - 160] - out_pert["est_audio"][:, : m0 * 640 - 160]).abs().max().item() < 1e-6
    assert (out_orig["pvad_prob_25hz"][:, :m0] - out_pert["pvad_prob_25hz"][:, :m0]).abs().max().item() < 1e-6

    # 2. Exact 40ms step-by-step stateful equivalence (< 1e-5 across all 16 frames!)
    st = model.init_streaming_state(1, device=mix.device, dtype=torch.float32)
    chunks: list[torch.Tensor] = []
    pvads: list[torch.Tensor] = []
    for t in range(T_f):
        so, st = model.step_40ms(mix[:, t * 640 : (t + 1) * 640], vid[:, t : t + 1], st)
        chunks.append(so["est_audio_chunk_640"])
        pvads.append(so["pvad_prob_25hz"])
    assert (torch.cat(chunks, dim=-1) - out_orig["est_audio_streaming"]).abs().max().item() < 1e-5
    assert (torch.cat(pvads, dim=-1) - out_orig["pvad_prob_25hz"]).abs().max().item() < 1e-5

    # 3. End-to-end infer_causal_streaming engine check
    vid_u8 = np.random.default_rng(9).integers(30, 220, size=(T_f, 112, 112, 3), dtype=np.uint8)
    res = infer_causal_streaming(model, mix[0].numpy(), vid_u8, device=torch.device("cpu"))
    assert res["extracted_audio_16k"].shape == (T_f * 640,) and res["num_chunks"] == T_f


def test_streaming_teacher_distillation_excludes_teacher_from_deploy_params(tmp_path: Path) -> None:
    fake_teacher = NativeAVHuBERTVisualEncoder(embed_dim=64, ffn_dim=128, num_heads=4, num_layers=2)
    ckpt_p = tmp_path / "mini_avhubert.pt"
    torch.save({"model": fake_teacher.state_dict()}, str(ckpt_p))

    cfg_no_t = load_trainer_config(
        overrides=["model.arch=causal_av_subband_stream", "visual.mode=causal_dual_student", "visual.face_dim=32", "visual.fused_dim=48", "separator.emb_dim=24", "separator.num_blocks=2", "separator.lstm_hidden=32"]
    )
    cfg_with_t = load_trainer_config(
        overrides=[f"visual.avhubert_ckpt_path={ckpt_p}", "model.arch=causal_av_subband_stream", "visual.mode=causal_dual_student", "visual.face_dim=32", "visual.fused_dim=48", "separator.emb_dim=24", "separator.num_blocks=2", "separator.lstm_hidden=32"]
    )
    m_deploy = CausalAVSubbandStreamNet(cfg_no_t)
    m_distill = CausalAVSubbandStreamNet(cfg_with_t).train()
    # Only the linear 48 -> 64 projection head is added to student params; teacher is NOT registered!
    p_deploy = sum(p.numel() for p in m_deploy.parameters())
    p_distill = sum(p.numel() for p in m_distill.parameters())
    assert (p_distill - p_deploy) == (48 * 64 + 64)
    out = m_distill(torch.randn(1, 4 * 640) * 0.05, torch.rand(1, 4, 3, 112, 112))
    assert float(out["distill_loss"].item()) > 0.0
