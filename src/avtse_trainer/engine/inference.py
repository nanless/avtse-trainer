"""Long-Video Overlap-Add (`Large`) & Stateful 40ms Causal Streaming (`Streaming`) Inference Engines."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from torch import nn

from avtse_trainer.config import TrainerConfig
from avtse_trainer.models.streaming_subband import CausalAVSubbandStreamNet


def _build_ola_frame_window(n_frames: int, spf: int = 640) -> tuple[np.ndarray, np.ndarray]:
    t_f = np.arange(n_frames, dtype=np.float32) + 0.5
    win_f = np.maximum((np.sin(math.pi * t_f / float(n_frames)) ** 2).astype(np.float32), 1e-3)
    t_s = np.arange(n_frames * spf, dtype=np.float32) + 0.5
    win_s = np.maximum((np.sin(math.pi * t_s / float(n_frames * spf)) ** 2).astype(np.float32), 1e-3)
    return win_f, win_s


def apply_causal_hysteresis_hold(
    raw_audio_16k: np.ndarray,
    pvad_prob_25hz: np.ndarray,
    *,
    open_thresh: float = 0.45,
    close_thresh: float = 0.25,
    min_hold_frames: int = 4,
    spf: int = 640,
) -> np.ndarray:
    """Causal Schmitt-trigger hysteresis with explicit `min_hold_frames` plosive/pause protection."""
    n_f = len(pvad_prob_25hz)
    gate_25hz = np.zeros(n_f, dtype=np.float32)
    is_open = False
    hold_rem = 0
    min_h = max(0, int(min_hold_frames))

    for t in range(n_f):
        p = float(pvad_prob_25hz[t])
        if p >= open_thresh:
            is_open = True
            hold_rem = min_h
        elif is_open:
            if p >= close_thresh:
                hold_rem = min_h
            elif hold_rem > 0:
                hold_rem -= 1
            else:
                is_open = False
        gate_25hz[t] = 1.0 if is_open else 0.0

    gate_16k = np.repeat(gate_25hz, spf)[: len(raw_audio_16k)]
    return (raw_audio_16k[: len(gate_16k)] * gate_16k).astype(np.float32)


@torch.no_grad()
def infer_causal_streaming(
    model: CausalAVSubbandStreamNet,
    mixture_audio_16k: np.ndarray,
    aligned_face_rgb_uint8: np.ndarray,
    *,
    device: torch.device,
    open_thresh: float = 0.45,
    close_thresh: float = 0.25,
    min_hold_frames: int = 4,
) -> dict[str, Any]:
    """Execute strict frame-by-frame (`40.0 ms` = `640` samples + `1` video frame) causal streaming."""
    model.eval()
    spf = 640
    total_frames = min(int(aligned_face_rgb_uint8.shape[0]), len(mixture_audio_16k) // spf)
    if total_frames <= 0:
        raise ValueError("Empty video or audio passed to infer_causal_streaming.")
    mix = np.asarray(mixture_audio_16k[: total_frames * spf], dtype=np.float32)
    vid = np.asarray(aligned_face_rgb_uint8[:total_frames], dtype=np.uint8)

    state = model.init_streaming_state(batch_size=1, device=device, dtype=torch.float32)
    wav_chunks: list[np.ndarray] = []
    pvad_chunks: list[float] = []
    for t in range(total_frames):
        c_aud = torch.from_numpy(mix[t * spf : (t + 1) * spf]).unsqueeze(0).to(device)
        c_vid = (
            torch.from_numpy(np.ascontiguousarray(vid[t : t + 1]))
            .permute(0, 3, 1, 2)
            .unsqueeze(0)
            .to(device, dtype=torch.float32)
            / 255.0
        )
        step_out, state = model.step_40ms(c_aud, c_vid, state)
        wav_chunks.append(step_out["est_audio_chunk_640"][0].cpu().numpy())
        pvad_chunks.append(float(step_out["pvad_prob_25hz"][0, 0].cpu().item()))

    raw_streaming = np.concatenate(wav_chunks, axis=0).astype(np.float32)
    tail_160 = state.syn_cache[0].cpu().numpy().astype(np.float32)
    raw_aligned = np.concatenate([raw_streaming[model.hop_length :], tail_160], axis=0).astype(np.float32)
    pvad_25hz = np.asarray(pvad_chunks, dtype=np.float32)
    clamped = apply_causal_hysteresis_hold(
        raw_aligned, pvad_25hz, open_thresh=open_thresh, close_thresh=close_thresh, min_hold_frames=min_hold_frames
    )
    return {
        "extracted_audio_16k": clamped,
        "raw_unclamped_audio_16k": raw_aligned,
        "raw_streaming_delayed_audio_16k": raw_streaming,
        "pvad_prob_25hz": pvad_25hz,
        "num_frames_25hz": total_frames,
        "duration_sec": round(total_frames / 25.0, 3),
        "num_chunks": total_frames,
        "clamped_zero_sample_ratio": round(float(np.mean(np.abs(clamped) < 1e-7)), 4),
    }


@torch.no_grad()
def infer_longform_stream(
    model: nn.Module,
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
    """Run arbitrary-length sliding-window Overlap-Add inference with `min_hold_frames` hysteresis."""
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
        c_mix = torch.from_numpy(mix[st_s:ed_s]).unsqueeze(0).to(device)
        c_vid = (
            torch.from_numpy(np.ascontiguousarray(vid[st_f:ed_f]))
            .permute(0, 3, 1, 2)
            .unsqueeze(0)
            .to(device, dtype=torch.float32)
            / 255.0
        )
        out = model(c_mix, c_vid, initial_speaker_memory=running_memory)
        running_memory = out["speaker_memory"]
        cw = out["est_audio"][0].cpu().numpy().astype(np.float64)
        cp = out["pvad_prob_25hz"][0].cpu().numpy().astype(np.float64)
        if len(starts) == 1:
            acc_wav[st_s:ed_s], wsum_wav[st_s:ed_s] = cw, 1.0
            acc_pvad[st_f:ed_f], wsum_pvad[st_f:ed_f] = cp, 1.0
        else:
            acc_wav[st_s:ed_s] += cw * ws_16k
            wsum_wav[st_s:ed_s] += ws_16k
            acc_pvad[st_f:ed_f] += cp * wf_25hz
            wsum_pvad[st_f:ed_f] += wf_25hz

    raw_est_wav = (acc_wav / np.maximum(wsum_wav, 1e-8)).astype(np.float32)
    pvad_25hz = (acc_pvad / np.maximum(wsum_pvad, 1e-8)).astype(np.float32)
    clamped_wav = apply_causal_hysteresis_hold(
        raw_est_wav,
        pvad_25hz,
        open_thresh=open_thresh,
        close_thresh=close_thresh,
        min_hold_frames=min_hold_frames,
        spf=spf,
    )
    return {
        "extracted_audio_16k": clamped_wav,
        "raw_unclamped_audio_16k": raw_est_wav,
        "pvad_prob_25hz": pvad_25hz,
        "num_frames_25hz": total_frames,
        "duration_sec": round(total_frames / 25.0, 3),
        "num_chunks": len(starts),
        "clamped_zero_sample_ratio": round(float(np.mean(np.abs(clamped_wav) < 1e-7)), 4),
    }


def extract_target_from_video_file(
    model: nn.Module,
    cfg: TrainerConfig,
    video_path: str | Path,
    out_wav_path: str | Path,
    *,
    device: torch.device,
    audio_path: str | Path | None = None,
    anchor_xy_norm: tuple[float, float] | None = None,
    insightface_root: str | Path | None = None,
) -> dict[str, Any]:
    """End-to-end extraction from raw MP4/MKV -> stabilized `112x112` face -> offline OLA or 40ms streaming WAV."""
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

    open_t = float(cfg.get("inference.hysteresis_open_thresh", 0.45))
    close_t = float(cfg.get("inference.hysteresis_close_thresh", 0.25))
    hold_f = int(cfg.get("inference.min_hold_frames_25hz", 4))
    if isinstance(model, CausalAVSubbandStreamNet):
        res = infer_causal_streaming(
            model, decoded.audio_16k, vis_track.face_rgb, device=device, open_thresh=open_t, close_thresh=close_t, min_hold_frames=hold_f
        )
    else:
        res = infer_longform_stream(
            model,
            decoded.audio_16k,
            vis_track.face_rgb,
            device=device,
            window_sec=float(cfg.get("inference.window_sec", 16.0)),
            hop_sec=float(cfg.get("inference.hop_sec", 8.0)),
            open_thresh=open_t,
            close_thresh=close_t,
            min_hold_frames=hold_f,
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
