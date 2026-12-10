"""Full-Suite 4-Regime (`SQ/SS/QS/QQ`) Perceptual Evaluator & Hardware Complexity / RTF Profiler."""
from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.signal import resample_poly
import torch
from torch import nn

from avtse_curator.losses.metrics import evaluate_longform_avtse_episode
from avtse_trainer.engine.inference import apply_causal_hysteresis_hold
from avtse_trainer.models.streaming_subband import CausalAVSubbandStreamNet


def _si_sdr_db(est: np.ndarray, ref: np.ndarray) -> float:
    s = np.asarray(ref, dtype=np.float64)
    sh = np.asarray(est, dtype=np.float64)
    e_s = float(np.dot(s, s))
    if e_s < 1e-9:
        return float("nan")
    e_sh = float(np.dot(sh, sh))
    if e_sh <= max(1e-12, 1e-10 * e_s):
        return -30.0
    alpha = float(np.dot(sh, s)) / e_s
    proj = alpha * s
    err = sh - proj
    num = float(np.dot(proj, proj))
    den = float(np.dot(err, err))
    if num <= 1e-12 * e_sh:
        return -30.0
    return float(max(-30.0, 10.0 * np.log10(num / max(den, 1e-12 * num))))


def _ss_sdr_db(est: np.ndarray, ref: np.ndarray) -> float:
    s = np.asarray(ref, dtype=np.float64)
    sh = np.asarray(est, dtype=np.float64)
    e_s = float(np.dot(s, s))
    if e_s < 1e-9:
        return float("nan")
    err = sh - s
    return float(10.0 * np.log10((e_s + 1e-12) / (np.dot(err, err) + 1e-12)))


def compute_stoi_16k(clean_16k: np.ndarray, est_16k: np.ndarray) -> float:
    """Pure NumPy/SciPy Short-Time Objective Intelligibility (Taal et al. 2011) at 16kHz."""
    n = min(len(clean_16k), len(est_16k))
    if n < 6400:
        return float("nan")
    x = resample_poly(np.asarray(clean_16k[:n], dtype=np.float64), 5, 8)
    y = resample_poly(np.asarray(est_16k[:n], dtype=np.float64), 5, 8)
    win_len, hop, n_fft = 256, 128, 512
    if len(x) < win_len + 30 * hop:
        return float("nan")
    w = np.hanning(win_len)
    n_fr = 1 + (len(x) - win_len) // hop
    idx = np.arange(win_len)[None, :] + hop * np.arange(n_fr)[:, None]
    X = np.abs(np.fft.rfft(x[idx] * w, n=n_fft, axis=-1)) ** 2
    Y = np.abs(np.fft.rfft(y[idx] * w, n=n_fft, axis=-1)) ** 2
    cf = 150.0 * (2.0 ** (np.arange(15) / 3.0))
    fl, fh = cf * (2.0 ** (-1.0 / 6.0)), cf * (2.0 ** (1.0 / 6.0))
    freqs = np.linspace(0.0, 5000.0, n_fft // 2 + 1)
    obm = np.zeros((15, len(freqs)), dtype=np.float64)
    for b in range(15):
        m = (freqs >= fl[b]) & (freqs < fh[b])
        if not np.any(m):
            m[int(np.argmin(np.abs(freqs - cf[b])))] = True
        obm[b, m] = 1.0
    Xb, Yb = np.sqrt(np.maximum(X @ obm.T, 1e-12)), np.sqrt(np.maximum(Y @ obm.T, 1e-12))
    e_fr = 10.0 * np.log10(np.sum(Xb ** 2, axis=-1) + 1e-12)
    keep = e_fr >= (np.max(e_fr) - 40.0)
    Xb, Yb = Xb[keep], Yb[keep]
    if len(Xb) < 30:
        return float("nan")
    beta = 10.0 ** (15.0 / 20.0)
    corrs = []
    for m in range(0, len(Xb) - 30 + 1, 2):
        xm = Xb[m : m + 30]
        ym = Yb[m : m + 30]
        alpha = np.sqrt(np.sum(xm ** 2, axis=0, keepdims=True) / (np.sum(ym ** 2, axis=0, keepdims=True) + 1e-12))
        ym_c = np.minimum(ym * alpha, xm * (1.0 + beta))
        xm_z = xm - xm.mean(axis=0, keepdims=True)
        ym_z = ym_c - ym_c.mean(axis=0, keepdims=True)
        num = np.sum(xm_z * ym_z, axis=0)
        den = np.sqrt(np.sum(xm_z ** 2, axis=0) * np.sum(ym_z ** 2, axis=0)) + 1e-12
        vb = np.sum(xm ** 2, axis=0) > 1e-8
        if np.any(vb):
            corrs.append(float(np.mean((num / den)[vb])))
    return float(np.mean(corrs)) if corrs else float("nan")


def compute_estoi_16k(clean_16k: np.ndarray, est_16k: np.ndarray) -> float:
    """Pure NumPy/SciPy Extended Short-Time Objective Intelligibility (Jensen & Taal 2016) at 16kHz."""
    n = min(len(clean_16k), len(est_16k))
    if n < 6400:
        return float("nan")
    x = resample_poly(np.asarray(clean_16k[:n], dtype=np.float64), 5, 8)
    y = resample_poly(np.asarray(est_16k[:n], dtype=np.float64), 5, 8)
    win_len, hop, n_fft = 256, 128, 512
    if len(x) < win_len + 30 * hop:
        return float("nan")
    w = np.hanning(win_len)
    n_fr = 1 + (len(x) - win_len) // hop
    idx = np.arange(win_len)[None, :] + hop * np.arange(n_fr)[:, None]
    X = np.abs(np.fft.rfft(x[idx] * w, n=n_fft, axis=-1)) ** 2
    Y = np.abs(np.fft.rfft(y[idx] * w, n=n_fft, axis=-1)) ** 2
    cf = 150.0 * (2.0 ** (np.arange(15) / 3.0))
    fl = cf * (2.0 ** (-1.0 / 6.0))
    fh = cf * (2.0 ** (1.0 / 6.0))
    freqs = np.linspace(0.0, 5000.0, n_fft // 2 + 1)
    obm = np.zeros((15, len(freqs)), dtype=np.float64)
    for b in range(15):
        m = (freqs >= fl[b]) & (freqs < fh[b])
        if not np.any(m):
            m[int(np.argmin(np.abs(freqs - cf[b])))] = True
        obm[b, m] = 1.0
    Xb = np.sqrt(np.maximum(X @ obm.T, 1e-12))  # (T, 15)
    Yb = np.sqrt(np.maximum(Y @ obm.T, 1e-12))
    e_fr = 10.0 * np.log10(np.sum(Xb ** 2, axis=-1) + 1e-12)
    keep = e_fr >= (np.max(e_fr) - 40.0)
    Xb, Yb = Xb[keep], Yb[keep]
    if len(Xb) < 30:
        return float("nan")
    N = 30
    corrs: list[float] = []
    for m in range(0, len(Xb) - N + 1, 2):
        S = Xb[m : m + N].T.copy()  # (15, 30)
        D = Yb[m : m + N].T.copy()
        for mat in (S, D):
            mat -= mat.mean(axis=1, keepdims=True)
            mat /= np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
            mat -= mat.mean(axis=0, keepdims=True)
            mat /= np.linalg.norm(mat, axis=0, keepdims=True) + 1e-12
        corrs.append(float(np.mean(np.sum(S * D, axis=0))))
    return float(np.mean(corrs)) if corrs else float("nan")


def _auroc_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    yt = (np.asarray(y_true) >= 0.5).astype(np.int32)
    ys = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(ys)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(ys) + 1, dtype=np.float64)
    pos_rank_sum = float(np.sum(ranks[yt == 1]))
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg))


def compute_4regime_episode_metrics(
    est_wav: np.ndarray,
    tar_wav: np.ndarray,
    mix_wav: np.ndarray,
    target_pvad_25hz: np.ndarray,
    pred_pvad_25hz: np.ndarray,
) -> dict[str, float]:
    """Compute full 4-regime (`SQ / SS / QS / QQ`) + overall active & silent metrics."""
    base = evaluate_longform_avtse_episode(est_wav, tar_wav, mix_wav, target_pvad_25hz)
    spf = 640
    T_f = min(len(target_pvad_25hz), len(est_wav) // spf, len(tar_wav) // spf, len(mix_wav) // spf)
    est = np.asarray(est_wav[: T_f * spf], dtype=np.float32)
    tar = np.asarray(tar_wav[: T_f * spf], dtype=np.float32)
    mix = np.asarray(mix_wav[: T_f * spf], dtype=np.float32)
    inter = mix - tar
    inter_rms = np.sqrt(np.mean(inter.reshape(T_f, spf) ** 2, axis=-1))
    tar_act = np.asarray(target_pvad_25hz[:T_f]) >= 0.5
    int_act = inter_rms >= 0.008  # > -42 dBFS interferer activity

    sq_16k = np.repeat(tar_act & (~int_act), spf)
    ss_16k = np.repeat(tar_act & int_act, spf)
    qs_16k = np.repeat((~tar_act) & int_act, spf)
    qq_16k = np.repeat((~tar_act) & (~int_act), spf)
    act_16k = np.repeat(tar_act, spf)

    out = dict(base)
    out["active_ss_sdr_db"] = _ss_sdr_db(est[act_16k], tar[act_16k]) if np.sum(act_16k) >= 3200 else float("nan")
    out["active_stoi"] = compute_stoi_16k(tar[act_16k], est[act_16k]) if np.sum(act_16k) >= 6400 else float("nan")
    out["active_estoi"] = compute_estoi_16k(tar[act_16k], est[act_16k]) if np.sum(act_16k) >= 6400 else float("nan")
    if np.sum(sq_16k) >= 3200:
        out["sq_si_sdri_db"] = _si_sdr_db(est[sq_16k], tar[sq_16k]) - _si_sdr_db(mix[sq_16k], tar[sq_16k])
    else:
        out["sq_si_sdri_db"] = float("nan")
    if np.sum(ss_16k) >= 3200:
        out["ss_si_sdri_db"] = _si_sdr_db(est[ss_16k], tar[ss_16k]) - _si_sdr_db(mix[ss_16k], tar[ss_16k])
    else:
        out["ss_si_sdri_db"] = float("nan")
    if np.sum(qs_16k) >= 1600:
        e_est_qs = float(np.mean(est[qs_16k] ** 2)) + 1e-12
        e_mix_qs = float(np.mean(mix[qs_16k] ** 2)) + 1e-12
        out["qs_esr_db"] = float(10.0 * np.log10(e_est_qs / e_mix_qs))
    else:
        out["qs_esr_db"] = float("nan")
    if np.sum(qq_16k) >= 1600:
        out["qq_dbfs"] = float(10.0 * np.log10(float(np.mean(est[qq_16k] ** 2)) + 1e-12))
    else:
        out["qq_dbfs"] = float("nan")
    gt_b = (np.asarray(target_pvad_25hz[:T_f]) >= 0.5)
    pr_b = (np.asarray(pred_pvad_25hz[:T_f]) >= 0.5)
    tp = float(np.sum(gt_b & pr_b))
    out["pvad_f1"] = float((2.0 * tp) / max(1.0, float(np.sum(gt_b) + np.sum(pr_b))))
    out["pvad_auroc"] = _auroc_binary(target_pvad_25hz[:T_f], pred_pvad_25hz[:T_f])
    return out


@torch.no_grad()
def count_model_macs_per_sec(model: nn.Module, device: torch.device, duration_sec: float = 2.0) -> float:
    """Exact forward-hook MAC counter (Linear, Conv1d/2d/3d/Transpose2d, GRU, LSTM, RoPE-MHSA) in GMACs/s."""
    from avtse_trainer.models.rope_blocks import RoPEMultiHeadSelfAttention

    total_macs = 0.0
    hooks: list[Any] = []

    def _hook(mod: nn.Module, inp: tuple[Any, ...], out: Any) -> None:
        nonlocal total_macs
        if isinstance(mod, nn.Linear) and isinstance(out, torch.Tensor):
            total_macs += float(out.numel() * mod.in_features)
        elif isinstance(mod, (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.ConvTranspose2d)) and isinstance(out, torch.Tensor):
            k_ops = int(np.prod(mod.kernel_size)) * (mod.in_channels // mod.groups)
            total_macs += float(out.numel() * k_ops)
        elif isinstance(mod, (nn.GRU, nn.LSTM)) and inp and isinstance(inp[0], torch.Tensor):
            x_in = inp[0]
            gates = 3 if isinstance(mod, nn.GRU) else 4
            dirs = 2 if mod.bidirectional else 1
            steps = x_in.shape[0] * x_in.shape[1]
            total_macs += float(steps * dirs * mod.num_layers * gates * (mod.input_size * mod.hidden_size + mod.hidden_size ** 2))
        elif isinstance(mod, RoPEMultiHeadSelfAttention) and inp and isinstance(inp[0], torch.Tensor):
            B, L, D = inp[0].shape
            total_macs += float(2 * B * (L ** 2) * D)  # QK^T + Attn*V

    for m in model.modules():
        hooks.append(m.register_forward_hook(_hook))
    try:
        model.eval()
        T_f = max(25, int(round(duration_sec * 25.0)))
        mix = torch.zeros((1, T_f * 640), device=device, dtype=torch.float32)
        vid = torch.zeros((1, T_f, 3, 112, 112), device=device, dtype=torch.float32)
        _ = model(mix, vid)
    finally:
        for h in hooks:
            h.remove()
    return float(total_macs / (float(T_f) / 25.0) / 1e9)


@torch.no_grad()
def profile_model_complexity_and_rtf(
    model: nn.Module,
    device: torch.device,
    *,
    duration_sec: float = 4.0,
    measure_cpu_1thread: bool = True,
) -> dict[str, Any]:
    """Measure Params (M), GMACs/s, Algorithmic Latency (ms), GPU RTF, 1-Thread CPU RTF & Causality Audit."""
    model.eval()
    deploy_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    macs_g = count_model_macs_per_sec(model, device, duration_sec=min(duration_sec, 4.0))
    lat_info = model.latency_report() if hasattr(model, "latency_report") else {"bimodal_chunk_latency_ms": 16000.0}

    T_f = max(25, int(round(duration_sec * 25.0)))
    real_dur = float(T_f) / 25.0
    mix = torch.randn((1, T_f * 640), device=device, dtype=torch.float32) * 0.05
    vid = torch.rand((1, T_f, 3, 112, 112), device=device, dtype=torch.float32)

    # Warmup + Timed Batch & Step RTF on target device
    _ = model(mix, vid)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    _ = model(mix, vid)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    batch_rtf = (time.perf_counter() - t0) / real_dur

    step_rtf = batch_rtf
    pert_err = float("nan")
    equiv_err = float("nan")
    if isinstance(model, CausalAVSubbandStreamNet):
        st = model.init_streaming_state(1, device=device)
        _, _ = model.step_40ms(mix[:, :640], vid[:, :1], st)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        st = model.init_streaming_state(1, device=device)
        ts0 = time.perf_counter()
        chunks: list[torch.Tensor] = []
        for i in range(T_f):
            so, st = model.step_40ms(mix[:, i * 640 : (i + 1) * 640], vid[:, i : i + 1], st)
            chunks.append(so["est_audio_chunk_640"])
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        step_rtf = (time.perf_counter() - ts0) / real_dur
        step_cat = torch.cat(chunks, dim=-1)
        batch_out = model(mix, vid)
        equiv_err = float((step_cat - batch_out["est_audio_streaming"]).abs().max().item())

        # Perturbation zero-future-leakage audit at midpoint frame m0
        m0 = T_f // 2
        mix_p = mix.clone()
        vid_p = vid.clone()
        mix_p[:, m0 * 640 :] = torch.randn_like(mix_p[:, m0 * 640 :]) * 0.5
        vid_p[:, m0:] = torch.rand_like(vid_p[:, m0:])
        out_p = model(mix_p, vid_p)
        pert_err = float((batch_out["est_audio_streaming"][:, : m0 * 640] - out_p["est_audio_streaming"][:, : m0 * 640]).abs().max().item())

    cpu_1t_rtf = float("nan")
    if measure_cpu_1thread:
        prev_t = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            T_cpu = min(T_f, 50)  # 2.0s single-thread CPU benchmark
            dur_cpu = float(T_cpu) / 25.0
            mix_c = mix[:, : T_cpu * 640].cpu()
            vid_c = vid[:, :T_cpu].cpu()
            model_cpu = model.cpu()
            if isinstance(model_cpu, CausalAVSubbandStreamNet):
                stc = model_cpu.init_streaming_state(1, device=torch.device("cpu"))
                tc0 = time.perf_counter()
                for i in range(T_cpu):
                    _, stc = model_cpu.step_40ms(mix_c[:, i * 640 : (i + 1) * 640], vid_c[:, i : i + 1], stc)
                cpu_1t_rtf = (time.perf_counter() - tc0) / dur_cpu
            else:
                tc0 = time.perf_counter()
                _ = model_cpu(mix_c, vid_c)
                cpu_1t_rtf = (time.perf_counter() - tc0) / dur_cpu
        finally:
            torch.set_num_threads(prev_t)
            model.to(device)

    return {
        "deploy_params_m": round(deploy_params / 1e6, 4),
        "trainable_params_m": round(trainable_params / 1e6, 4),
        "macs_g_per_sec": round(macs_g, 4),
        "batch_rtf_on_device": round(batch_rtf, 5),
        "streaming_step_rtf_on_device": round(step_rtf, 5),
        "cpu_1thread_rtf": round(cpu_1t_rtf, 4) if np.isfinite(cpu_1t_rtf) else None,
        "causality_perturbation_max_err": pert_err if np.isfinite(pert_err) else None,
        "streaming_step_equiv_max_err": equiv_err if np.isfinite(equiv_err) else None,
        **lat_info,
    }


@torch.no_grad()
def evaluate_model_full_benchmark(
    model: nn.Module,
    val_loader: Any,
    device: torch.device,
    *,
    max_batches: int | None = None,
    open_thresh: float = 0.45,
    close_thresh: float = 0.25,
    min_hold_frames: int = 4,
    dnsmos_primary_onnx: str | Path | None = None,
    dnsmos_p808_onnx: str | Path | None = None,
    redimnet_onnx: str | Path | None = None,
) -> dict[str, float]:
    """Evaluate held-out DataLoader across 4 regimes (`SQ/SS/QS/QQ`), ESTOI, DNSMOS & ReDimNet2-Plus SIM."""
    model.eval()
    dns_scorer = None
    spk_embedder = None
    dev_idx = int(device.index or 0) if device.type == "cuda" else 0
    if dnsmos_primary_onnx:
        p_dns = Path(dnsmos_primary_onnx)
        if not p_dns.is_file():
            raise FileNotFoundError(f"DNSMOS primary ONNX not found: {p_dns}")
        if dnsmos_p808_onnx and not Path(dnsmos_p808_onnx).is_file():
            raise FileNotFoundError(f"DNSMOS P.808 ONNX not found: {dnsmos_p808_onnx}")
        from avtse_curator.audio.onnx_models import DNSMOSP835Scorer

        dns_scorer = DNSMOSP835Scorer(
            p_dns, p808_onnx_path=dnsmos_p808_onnx, device_id=dev_idx
        )
    if redimnet_onnx:
        p_sv = Path(redimnet_onnx)
        if not p_sv.exists():
            raise FileNotFoundError(f"ReDimNet2-Plus ONNX not found: {p_sv}")
        from avtse_curator.audio.onnx_models import ReDimNet2PlusSV

        spk_embedder = ReDimNet2PlusSV(p_sv, device_id=dev_idx)

    agg: dict[str, list[float]] = {}
    for b_idx, batch in enumerate(val_loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        mix = batch["mixture_audio"].to(device)
        tar = batch["target_audio"].to(device)
        vid = batch["target_video"].to(device)
        pvad = batch["target_pvad"].to(device)
        vf = batch["valid_frames_25hz"].to(device)

        out = model(mix, vid, valid_frames_25hz=vf)
        for i in range(mix.shape[0]):
            n_f = int(vf[i].item())
            n_s = n_f * 640
            raw_w = out["est_audio"][i, :n_s].cpu().numpy()
            pred_p = out["pvad_prob_25hz"][i, :n_f].cpu().numpy()
            clamped_w = apply_causal_hysteresis_hold(
                raw_w, pred_p, open_thresh=open_thresh, close_thresh=close_thresh, min_hold_frames=min_hold_frames
            )
            tar_w = tar[i, :n_s].cpu().numpy()
            mix_w = mix[i, :n_s].cpu().numpy()
            gt_p = pvad[i, :n_f].cpu().numpy()

            ep = compute_4regime_episode_metrics(clamped_w, tar_w, mix_w, gt_p, pred_p)
            mix_ep = compute_4regime_episode_metrics(mix_w, tar_w, mix_w, gt_p, np.ones_like(gt_p))
            ep["mixture_active_si_sdr_db"] = mix_ep.get("active_si_sdr_db", float("nan"))
            ep["mixture_active_stoi"] = mix_ep.get("active_stoi", float("nan"))
            ep["mixture_active_estoi"] = mix_ep.get("active_estoi", float("nan"))

            act_mask = np.repeat(gt_p >= 0.5, 640)
            if np.sum(act_mask) >= 16000:
                est_act = clamped_w[act_mask]
                tar_act = tar_w[act_mask]
                if dns_scorer is not None:
                    dns = dns_scorer.score_clip(est_act)
                    mdns = dns_scorer.score_clip(mix_w[act_mask])
                    ep["dnsmos_sig"], ep["dnsmos_bak"], ep["dnsmos_ovrl"] = float(dns.sig), float(dns.bak), float(dns.ovrl)
                    ep["dnsmos_p808"] = float(dns.p808 or 0.0)
                    ep["mixture_dnsmos_sig"] = float(mdns.sig)
                    ep["mixture_dnsmos_bak"] = float(mdns.bak)
                    ep["mixture_dnsmos_ovrl"] = float(mdns.ovrl)
                    ep["mixture_dnsmos_p808"] = float(mdns.p808 or 0.0)
                if spk_embedder is not None:
                    emb_e = spk_embedder.embed_one(est_act)
                    emb_t = spk_embedder.embed_one(tar_act)
                    emb_m = spk_embedder.embed_one(mix_w[act_mask])
                    ep["redimnet_sim_cos"] = float(np.dot(emb_e, emb_t))
                    ep["mixture_redimnet_sim_cos"] = float(np.dot(emb_m, emb_t))

            for k, v in ep.items():
                if isinstance(v, (int, float)) and np.isfinite(v):
                    agg.setdefault(k, []).append(float(v))

    return {k: round(float(np.mean(vals)), 4) for k, vals in agg.items() if vals}


def _inject_deterministic_post_lock_occlusion(
    vid_f32_or_u8: torch.Tensor,
    lock_frame: int,
    occ_type: str,
) -> torch.Tensor:
    """Deterministic post-lock visual perturbation (`full_occlusion`, `half_occlusion`, `turn_away`)."""
    out = vid_f32_or_u8.clone()
    is_hwc = out.shape[-1] == 3
    if not is_hwc:
        # (B, T, 3, H, W) -> operate via HWC view
        out_hwc = out.permute(0, 1, 3, 4, 2).contiguous()
    else:
        out_hwc = out
    B, T, H, W, _ = out_hwc.shape
    f0 = min(max(1, int(lock_frame)), T)
    if f0 >= T:
        return out
    is_u8 = out_hwc.dtype == torch.uint8
    scale = 255.0 if is_u8 else (255.0 if float(out_hwc.max().item()) > 2.0 else 1.0)

    if occ_type == "full_occlusion":
        # Preserve upper eyes [0:50%H], physically occlude lower face [50%H:100%H] (microphone/cup/mask)
        y0 = int(round(0.50 * H))
        val = int(round(0.16 * 255)) if is_u8 else (0.16 * scale)
        out_hwc[:, f0:, y0:, :, :] = val
    elif occ_type == "half_occlusion":
        # Left/bottom 50% mouth half-plane occluded (hand/cup), leaving half lip corner visible
        y0 = int(round(0.56 * H))
        x_mid = int(round(0.54 * W))
        val = int(round(0.28 * 255)) if is_u8 else (0.28 * scale)
        out_hwc[:, f0:, y0:, :x_mid, :] = val
    elif occ_type == "turn_away":
        # Progressive yaw foreshortening -> profile/back-of-head turn-away (>75 deg yaw, zero mouth pixels)
        span = T - f0
        bg = out_hwc[:, f0 - 1 : f0, : int(0.20 * H), : int(0.20 * W), :].float().mean(dim=(2, 3), keepdim=True)
        for dt in range(span):
            prog = min(1.0, float(dt + 1) / 8.0)
            keep_w = max(8, int(round(W * (1.0 - 0.78 * prog))))
            src = out_hwc[:, f0 + dt : f0 + dt + 1].float().permute(0, 1, 4, 2, 3).reshape(B, 3, H, W)
            comp = torch.nn.functional.interpolate(src, size=(H, keep_w), mode="bilinear", align_corners=False)
            canvas = bg.squeeze(1).permute(0, 3, 1, 2).expand(B, 3, H, W).clone()
            canvas[:, :, :, :keep_w] = (1.0 - 0.65 * prog) * comp + (0.65 * prog) * canvas[:, :, :, :keep_w]
            # Mouth half turned out of camera view once yaw > 55 deg
            canvas[:, :, int(0.52 * H) :, :, ] = bg.squeeze(1).permute(0, 3, 1, 2).expand(B, 3, H - int(0.52 * H), W)
            restored = canvas.permute(0, 2, 3, 1).unsqueeze(1)
            out_hwc[:, f0 + dt : f0 + dt + 1] = restored.clamp(0, 255).to(torch.uint8) if is_u8 else restored.to(out_hwc.dtype)
    else:
        raise ValueError(f"Unsupported occlusion type: {occ_type!r}")

    return out_hwc if is_hwc else out_hwc.permute(0, 1, 4, 2, 3).contiguous()


@torch.no_grad()
def evaluate_post_lock_occlusion_matrix(
    model: nn.Module,
    val_loader: Any,
    device: torch.device,
    *,
    lock_duration_sec: float = 2.0,
    max_batches: int | None = 12,
    open_thresh: float = 0.30,
    close_thresh: float = 0.14,
    min_hold_frames: int = 6,
) -> dict[str, Any]:
    """Evaluate `3 x 3` Post-Lock Lip-Occlusion Benchmark (`full_occlusion / half_occlusion / turn_away` x `0-2s / 2-5s / >5s`).

    For every episode with active target speech before and after `t_lock = lock_duration_sec`, runs:
      1. Matched unoccluded baseline forward pass -> per-bucket `unoccluded_si_sdri_db`
      2. Counterfactual post-lock occluded pass (`full_occlusion`, `half_occlusion`, `turn_away`) ->
         per-bucket `occluded_si_sdri_db`, `delta_si_sdri_db`, and `si_sdri_retention_pct`.
    """
    model.eval()
    occ_types = ("full_occlusion", "half_occlusion", "turn_away")
    buckets = (
        ("0_2s", 0.0, 2.0),
        ("2_5s", 2.0, 5.0),
        ("gt_5s", 5.0, 1e6),
    )
    lock_f = max(25, int(round(lock_duration_sec * 25.0)))
    spf = 640

    records: dict[str, dict[str, dict[str, list[float]]]] = {
        ot: {bk: {"unocc_si_sdri": [], "occ_si_sdri": []} for bk, _, _ in buckets}
        for ot in occ_types
    }

    for b_idx, batch in enumerate(val_loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        mix = batch["mixture_audio"].to(device)
        tar = batch["target_audio"].to(device)
        vid = batch["target_video"].to(device)
        pvad = batch["target_pvad"].to(device)
        vf = batch["valid_frames_25hz"].to(device)

        base_out = model(mix, vid, valid_frames_25hz=vf)
        occ_outs = {
            ot: model(mix, _inject_deterministic_post_lock_occlusion(vid, lock_f, ot), valid_frames_25hz=vf)
            for ot in occ_types
        }

        for i in range(mix.shape[0]):
            n_f = int(vf[i].item())
            if n_f <= lock_f + 15:
                continue
            gt_p = pvad[i, :n_f].cpu().numpy() >= 0.5
            # Require target speaker to have been seen & heard during [0, lock_f) to establish lock
            if int(np.sum(gt_p[:lock_f])) < 10:
                continue

            n_s = n_f * spf
            tar_w = tar[i, :n_s].cpu().numpy()
            mix_w = mix[i, :n_s].cpu().numpy()
            base_w = apply_causal_hysteresis_hold(
                base_out["est_audio"][i, :n_s].cpu().numpy(),
                base_out["pvad_prob_25hz"][i, :n_f].cpu().numpy(),
                open_thresh=open_thresh,
                close_thresh=close_thresh,
                min_hold_frames=min_hold_frames,
            )

            for ot in occ_types:
                occ_w = apply_causal_hysteresis_hold(
                    occ_outs[ot]["est_audio"][i, :n_s].cpu().numpy(),
                    occ_outs[ot]["pvad_prob_25hz"][i, :n_f].cpu().numpy(),
                    open_thresh=open_thresh,
                    close_thresh=close_thresh,
                    min_hold_frames=min_hold_frames,
                )
                for bk, t_lo, t_hi in buckets:
                    f_lo = lock_f + int(round(t_lo * 25.0))
                    f_hi = min(n_f, lock_f + int(round(t_hi * 25.0))) if t_hi < 1e5 else n_f
                    if f_hi <= f_lo:
                        continue
                    bk_frames = np.zeros(n_f, dtype=bool)
                    bk_frames[f_lo:f_hi] = gt_p[f_lo:f_hi]
                    if int(np.sum(bk_frames)) < 8:
                        continue
                    sm = np.repeat(bk_frames, spf)
                    mix_sdr = _si_sdr_db(mix_w[sm], tar_w[sm])
                    u_sdri = _si_sdr_db(base_w[sm], tar_w[sm]) - mix_sdr
                    o_sdri = _si_sdr_db(occ_w[sm], tar_w[sm]) - mix_sdr
                    if np.isfinite(u_sdri) and np.isfinite(o_sdri):
                        records[ot][bk]["unocc_si_sdri"].append(float(u_sdri))
                        records[ot][bk]["occ_si_sdri"].append(float(o_sdri))

    matrix: dict[str, dict[str, dict[str, float | int | None]]] = {}
    for ot in occ_types:
        matrix[ot] = {}
        for bk, _, _ in buckets:
            u_list = records[ot][bk]["unocc_si_sdri"]
            o_list = records[ot][bk]["occ_si_sdri"]
            if not u_list:
                matrix[ot][bk] = {
                    "num_episodes": 0,
                    "unoccluded_si_sdri_db": None,
                    "occluded_si_sdri_db": None,
                    "delta_si_sdri_db": None,
                    "si_sdri_retention_pct": None,
                }
                continue
            u_mean = float(np.mean(u_list))
            o_mean = float(np.mean(o_list))
            # Retention (%) relative to positive baseline SI-SDRi (or 100 * exp(delta/10) power retention when baseline <= 0.25 dB)
            if u_mean > 0.25:
                ret_pct = float(np.clip(100.0 * o_mean / u_mean, -100.0, 150.0))
            else:
                ret_pct = float(np.clip(100.0 * (10.0 ** ((o_mean - u_mean) / 10.0)), 0.0, 150.0))
            matrix[ot][bk] = {
                "num_episodes": len(u_list),
                "unoccluded_si_sdri_db": round(u_mean, 4),
                "occluded_si_sdri_db": round(o_mean, 4),
                "delta_si_sdri_db": round(o_mean - u_mean, 4),
                "si_sdri_retention_pct": round(ret_pct, 2),
            }
    return {"lock_duration_sec": lock_duration_sec, "matrix_3x3": matrix}
