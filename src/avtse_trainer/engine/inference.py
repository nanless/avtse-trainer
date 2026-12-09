"""Long-Video Zero-Normalization Overlap-Add Inference Engine with Anchored Speaker Memory & Hysteresis."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

from avtse_curator.losses.silence_aware_loss import InferenceSilenceGateAndMemoryAnchor
from avtse_trainer.config import TrainerConfig
from avtse_trainer.models.tfgridnet_avtse import AVTFGridNetV2


def _build_ola_frame_window(n_frames: int, spf: int = 640) -> tuple[np.ndarray, np.ndarray]:
    """Build smooth Half-Hann synthesis weights on both 25Hz frame grid and 16kHz sample grid."""
    t_f = np.arange(n_frames, dtype=np.float32) + 0.5
    win_f = (np.sin(math.pi * t_f / float(n_frames)) ** 2).astype(np.float32)
    win_f = np.maximum(win_f, 1e-3)

    t_s = np.arange(n_frames * spf, dtype=np.float32) + 0.5
    win_s = (np.sin(math.pi * t_s / float(n_frames * spf)) ** 2).astype(np.float32)
    win_s = np.maximum(win_s, 1e-3)
    return win_f, win_s


@torch.no_grad()
def infer_longform_stream(
    model: AVTFGridNetV2,
    mixture_audio_16k: np.ndarray,
    aligned_face_rgb_uint8: np.ndarray,
    *,
    device: torch.device,
    window_sec: float = 16.0,
    hop_sec: float = 8.0,
    open_thresh: float = 0.45,
    close_thresh: float = 0.25,
    min_hold_frames: int = 4,
) -> dict[str, Any]:
    """Run arbitrary-length (`10s` to `1h+`) AV-TSE inference WITHOUT local window RMS normalization.

    Carries the `pVAD`-anchored target speaker acoustic prototype across sliding windows and applies
    Schmitt-trigger hysteresis clamping so target-silent intervals output exact `0.0`.
    """
    model.eval()
    spf = 640
    total_frames = min(int(aligned_face_rgb_uint8.shape[0]), len(mixture_audio_16k) // spf)
    if total_frames <= 0:
        raise ValueError("Empty video or audio passed to infer_longform_stream.")
    total_samples = total_frames * spf
    mix = np.asarray(mixture_audio_16k[:total_samples], dtype=np.float32)
    vid = np.asarray(aligned_face_rgb_uint8[:total_frames], dtype=np.uint8)

    win_f = max(25, round(float(window_sec) * 25.0))
    hop_f = max(12, min(win_f, round(float(hop_sec) * 25.0)))

    if total_frames <= win_f:
        starts = [0]
        win_f = total_frames
    else:
        starts = list(range(0, total_frames - win_f + 1, hop_f))
        if starts[-1] + win_f < total_frames:
            starts.append(total_frames - win_f)

    acc_wav = np.zeros(total_samples, dtype=np.float64)
    wsum_wav = np.zeros(total_samples, dtype=np.float64)
    acc_pvad = np.zeros(total_frames, dtype=np.float64)
    wsum_pvad = np.zeros(total_frames, dtype=np.float64)

    wf_25hz, ws_16k = _build_ola_frame_window(win_f, spf=spf)
    running_memory: torch.Tensor | None = None

    for st_f in starts:
        ed_f = st_f + win_f
        st_s, ed_s = st_f * spf, ed_f * spf

        chunk_mix = torch.from_numpy(mix[st_s:ed_s]).unsqueeze(0).to(device)
        chunk_vid = (
            torch.from_numpy(np.ascontiguousarray(vid[st_f:ed_f]))
            .permute(0, 3, 1, 2)
            .unsqueeze(0)
            .to(device, dtype=torch.float32)
            / 255.0
        )
        out = model(chunk_mix, chunk_vid, initial_speaker_memory=running_memory)
        running_memory = out["speaker_memory"]

        c_wav = out["est_audio"][0].cpu().numpy().astype(np.float64)
        c_pvad = out["pvad_prob_25hz"][0].cpu().numpy().astype(np.float64)

        if len(starts) == 1:
            acc_wav[st_s:ed_s] = c_wav
            wsum_wav[st_s:ed_s] = 1.0
            acc_pvad[st_f:ed_f] = c_pvad
            wsum_pvad[st_f:ed_f] = 1.0
        else:
            acc_wav[st_s:ed_s] += c_wav * ws_16k
            wsum_wav[st_s:ed_s] += ws_16k
            acc_pvad[st_f:ed_f] += c_pvad * wf_25hz
            wsum_pvad[st_f:ed_f] += wf_25hz

    raw_est_wav = (acc_wav / np.maximum(wsum_wav, 1e-8)).astype(np.float32)
    pvad_25hz = (acc_pvad / np.maximum(wsum_pvad, 1e-8)).astype(np.float32)

    _ = min_hold_frames
    gate = InferenceSilenceGateAndMemoryAnchor(
        open_thresh=open_thresh,
        close_thresh=close_thresh,
        inactive_attenuation=0.0,
    )
    clamped_wav = (
        gate.apply_hysteresis_clamp(
            torch.from_numpy(raw_est_wav).unsqueeze(0),
            torch.from_numpy(pvad_25hz).unsqueeze(0),
        )[0]
        .numpy()
        .astype(np.float32)
    )
    silent_ratio = float(np.mean(np.abs(clamped_wav) < 1e-7))
    return {
        "extracted_audio_16k": clamped_wav,
        "raw_unclamped_audio_16k": raw_est_wav,
        "pvad_prob_25hz": pvad_25hz,
        "num_frames_25hz": total_frames,
        "duration_sec": round(total_frames / 25.0, 3),
        "num_chunks": len(starts),
        "clamped_zero_sample_ratio": round(silent_ratio, 4),
    }


def extract_target_from_video_file(
    model: AVTFGridNetV2,
    cfg: TrainerConfig,
    video_path: str | Path,
    out_wav_path: str | Path,
    *,
    device: torch.device,
    audio_path: str | Path | None = None,
    anchor_xy_norm: tuple[float, float] | None = None,
    insightface_root: str | Path | None = None,
) -> dict[str, Any]:
    """End-to-end extraction from a raw MP4/MKV video -> stabilized `112x112` face -> pure target WAV."""
    from avtse_curator.io.corpus_adapters import _decode_local_video_25fps_16k
    from avtse_curator.visual.cropper import extract_stabilized_visual_track
    from avtse_curator.visual.face_tracker import MultiFaceDetector, track_target_and_competitors

    decoded = _decode_local_video_25fps_16k(Path(video_path), Path(audio_path) if audio_path else None)
    detector = MultiFaceDetector(
        insightface_root or "/root/group-shared/voiceprint/models/avtse_engine/insightface",
        device_id=device.index if (device.type == "cuda" and device.index is not None) else 0,
        allow_fallback=True,
    )
    tracked = track_target_and_competitors(decoded.frames_rgb, detector, anchor_xy_norm=anchor_xy_norm)
    vis_track = extract_stabilized_visual_track(decoded.frames_rgb, tracked, crop_size=112)

    res = infer_longform_stream(
        model,
        decoded.audio_16k,
        vis_track.face_rgb,
        device=device,
        window_sec=float(cfg.get("inference.window_sec", 16.0)),
        hop_sec=float(cfg.get("inference.hop_sec", 8.0)),
        open_thresh=float(cfg.get("inference.hysteresis_open_thresh", 0.45)),
        close_thresh=float(cfg.get("inference.hysteresis_close_thresh", 0.25)),
        min_hold_frames=int(cfg.get("inference.min_hold_frames_25hz", 4)),
    )
    out_p = Path(out_wav_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_p), res["extracted_audio_16k"], 16000, subtype="PCM_16")
    return {
        "video_path": str(video_path),
        "out_wav_path": str(out_p),
        "face_detector_backend": detector.backend,
        "valid_face_ratio": round(tracked.valid_face_ratio, 4),
        "duration_sec": res["duration_sec"],
        "num_chunks": res["num_chunks"],
        "clamped_zero_sample_ratio": res["clamped_zero_sample_ratio"],
    }
