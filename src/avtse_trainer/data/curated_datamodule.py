"""Multi-Corpus Curated Asset Loader bridging `avtse-data-engine` outputs to PyTorch DDP DataLoaders."""
from __future__ import annotations

from collections.abc import Sequence
import hashlib
import inspect
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from avtse_curator.dataset.longform_mixer import (
    CleanSpeechClipItem,
    LongFormAVTSEDataset,
    collate_avtse_batch,
)
from avtse_trainer.config import TrainerConfig


def _is_val_speaker(group_id: str, val_ratio: float = 0.08) -> bool:
    h = int(hashlib.md5(group_id.encode("utf-8")).hexdigest()[:8], 16)
    return (h % 1000) < int(round(val_ratio * 1000))


def _scan_single_pool(
    dirs: Sequence[str | Path],
    admit_set: set[str],
) -> tuple[list[CleanSpeechClipItem], list[np.ndarray], dict[str, list[np.ndarray]]]:
    items: list[CleanSpeechClipItem] = []
    silent_pool: list[np.ndarray] = []
    silent_by_spk: dict[str, list[np.ndarray]] = {}
    tier_lookup: dict[str, tuple[str, str]] = {}

    for d in dirs:
        dp = Path(d)
        if not dp.exists():
            continue
        import pyarrow.parquet as pq

        for pq_p in sorted(dp.rglob("*.curated.parquet")):
            tbl = pq.read_table(str(pq_p))
            for row in tbl.to_pylist():
                for key in ("asset_pack", "silent_neg_pack"):
                    ap = row.get(key)
                    if ap:
                        tier_lookup[Path(str(ap)).name] = (
                            str(row.get("clean_tier", "")),
                            str(row.get("group_id", "")),
                        )

        for npz_p in sorted(dp.rglob("*.npz")):
            data = np.load(str(npz_p))
            stem_base = npz_p.name[:-8] if npz_p.name.endswith(".neg.npz") else npz_p.stem
            tier_info = tier_lookup.get(npz_p.name)
            grp = (
                tier_info[1]
                if (tier_info is not None and tier_info[1])
                else (stem_base.split("__")[1] if "__" in stem_base else stem_base)
            )

            # 1. Harvest pure silent `.neg.npz` asset packs
            if npz_p.name.endswith(".neg.npz"):
                neg_face = data["silent_face_rgb"] if "silent_face_rgb" in data.files else data["face_rgb"]
                if len(neg_face) >= 6:
                    silent_pool.append(neg_face)
                    silent_by_spk.setdefault(grp, []).append(neg_face)
                continue

            face = data["face_rgb"]
            states = data["frame_states"] if "frame_states" in data.files else np.ones(len(face), dtype=np.int8)
            sil_frames = (
                data["silent_face_rgb"]
                if "silent_face_rgb" in data.files
                else face[np.isin(states, [3, 4, 5])]
            )
            if len(sil_frames) >= 6:
                silent_pool.append(sil_frames)
                silent_by_spk.setdefault(grp, []).append(sil_frames)

            wav_p = npz_p.with_name(npz_p.stem + ".target.wav")
            if not wav_p.is_file():
                continue
            if tier_info is not None and tier_info[0] and tier_info[0] not in admit_set:
                continue
            wav, _ = sf.read(str(wav_p), dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=-1).astype(np.float32)
            if len(face) < 25 or len(wav) < len(face) * 640:
                continue
            items.append(
                CleanSpeechClipItem(
                    clip_id=npz_p.stem,
                    speaker_group_id=grp,
                    face_rgb=face,
                    clean_audio_16k=wav[: len(face) * 640],
                    silent_face_rgb=sil_frames if len(sil_frames) >= 4 else None,
                    brouhaha_c50_db=float(data["brouhaha_c50_db"]) if ("brouhaha_c50_db" in data.files and np.isfinite(float(data["brouhaha_c50_db"]))) else None,
                    real_occlusion_type_25hz=data["occlusion_type_25hz"] if "occlusion_type_25hz" in data.files else None,
                    real_occlusion_severity_25hz=data["occlusion_severity_25hz"] if "occlusion_severity_25hz" in data.files else None,
                )
            )
    return items, silent_pool, silent_by_spk


def _synth_fallback() -> tuple[list[CleanSpeechClipItem], list[CleanSpeechClipItem], list[np.ndarray]]:
    rng = np.random.default_rng(2026)
    items: list[CleanSpeechClipItem] = []
    sil_pool: list[np.ndarray] = []
    for spk_i in range(6):
        T_c = 75
        t_ax = np.arange(T_c * 640, dtype=np.float32) / 16000.0
        f0 = 115.0 + 32.0 * spk_i
        env = 0.35 + 0.65 * (0.5 * (1.0 - np.cos(2 * np.pi * 3.5 * t_ax)))
        wav_s = ((0.18 * np.sin(2 * np.pi * f0 * t_ax) + 0.07 * np.sin(4 * np.pi * f0 * t_ax)) * env).astype(np.float32)
        face_s = rng.integers(35, 215, size=(T_c, 112, 112, 3), dtype=np.uint8)
        sil_s = rng.integers(35, 215, size=(25, 112, 112, 3), dtype=np.uint8)
        sil_pool.append(sil_s)
        items.append(
            CleanSpeechClipItem(
                clip_id=f"synth_{spk_i}",
                speaker_group_id=f"synth_spk_{spk_i}",
                face_rgb=face_s,
                clean_audio_16k=wav_s,
                silent_face_rgb=sil_s,
            )
        )
    return items[:4], items[4:], sil_pool


def load_curated_pools_from_dirs(
    curated_dirs: Sequence[str | Path],
    *,
    val_curated_dirs: Sequence[str | Path] | None = None,
    admit_tiers: Sequence[str] = ("TIER_GOLD", "TIER_SILVER"),
    allow_synthetic_fallback: bool = True,
) -> tuple[list[CleanSpeechClipItem], list[CleanSpeechClipItem], list[np.ndarray]]:
    admit_set = set(admit_tiers)
    if val_curated_dirs:
        train_pool, sil_tr, _ = _scan_single_pool(curated_dirs, admit_set)
        val_raw, sil_va, _ = _scan_single_pool(val_curated_dirs, admit_set)
        tr_spks = {it.speaker_group_id for it in train_pool}
        val_pool = [it for it in val_raw if it.speaker_group_id not in tr_spks] or val_raw
        silent_pool = sil_tr + sil_va
    else:
        all_items, silent_pool, _ = _scan_single_pool(curated_dirs, admit_set)
        train_pool = [it for it in all_items if not _is_val_speaker(it.speaker_group_id)]
        val_pool = [it for it in all_items if _is_val_speaker(it.speaker_group_id)]
        if len(train_pool) >= 4 and len(val_pool) < 2:
            val_pool = train_pool[-2:]
            train_pool = train_pool[:-2]
        elif len(train_pool) >= 2 and len(val_pool) < 2:
            val_pool = list(train_pool)

    if (len(train_pool) < 2 or len(val_pool) < 2) and allow_synthetic_fallback:
        s_tr, s_va, s_sil = _synth_fallback()
        if len(train_pool) < 2:
            train_pool = s_tr
        if len(val_pool) < 2:
            val_pool = s_va
        silent_pool.extend(s_sil)
    return train_pool, val_pool, silent_pool


def build_avtse_dataloaders(
    cfg: TrainerConfig,
    *,
    distributed: bool = False,
    rank: int = 0,
    world_size: int = 1,
    allow_synthetic_fallback: bool = True,
) -> tuple[DataLoader[Any], DataLoader[Any], dict[str, int]]:
    tr_dirs = cfg.get("data.train_curated_dirs") or cfg.get("data.curated_dirs", [])
    va_dirs = cfg.get("data.val_curated_dirs") or None
    train_pool, val_pool, silent_pool = load_curated_pools_from_dirs(
        tr_dirs,
        val_curated_dirs=va_dirs,
        admit_tiers=cfg.get("data.admit_tiers", ["TIER_GOLD", "TIER_SILVER"]),
        allow_synthetic_fallback=allow_synthetic_fallback,
    )
    tr_spk_sil = {it.speaker_group_id: [it.silent_face_rgb] for it in train_pool if it.silent_face_rgb is not None}
    va_spk_sil = {it.speaker_group_id: [it.silent_face_rgb] for it in val_pool if it.silent_face_rgb is not None}
    has_spk_kw = "silent_face_by_speaker" in inspect.signature(LongFormAVTSEDataset.__init__).parameters
    tr_extra = {"silent_face_by_speaker": tr_spk_sil} if has_spk_kw else {}
    va_extra = {"silent_face_by_speaker": va_spk_sil} if has_spk_kw else {}

    extra_mix = dict(cfg.get("data.mix_cfg") or {})
    train_mix_cfg = {
        **extra_mix,
        "episode_min_s": float(cfg.get("data.train_episode_min_s", 15.0)),
        "episode_max_s": float(cfg.get("data.train_episode_max_s", 24.0)),
    }
    train_ds = LongFormAVTSEDataset(
        train_pool,
        silent_face_pool=silent_pool,
        mix_cfg=train_mix_cfg,
        epoch_length=int(cfg.get("data.train_epoch_length", 4000)),
        seed=int(cfg.get("experiment.seed", 2026)),
        **tr_extra,
    )
    val_ds = LongFormAVTSEDataset(
        val_pool,
        silent_face_pool=silent_pool,
        mix_cfg=extra_mix,
        fixed_duration_s=float(cfg.get("data.val_episode_s", 16.0)),
        epoch_length=int(cfg.get("data.val_epoch_length", 200)),
        seed=int(cfg.get("experiment.seed", 2026)) + 99991,
        **va_extra,
    )

    bs = int(cfg.get("data.batch_size", 2))
    nw = int(cfg.get("data.num_workers", 4))
    tr_samp = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True) if distributed else None
    va_samp = DistributedSampler(val_ds, num_replicas=world_size, rank=rank, shuffle=False) if distributed else None

    train_loader = DataLoader(
        train_ds,
        batch_size=bs,
        shuffle=(tr_samp is None),
        sampler=tr_samp,
        num_workers=nw,
        pin_memory=(torch.cuda.is_available() and nw > 0),
        collate_fn=collate_avtse_batch,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=bs,
        shuffle=False,
        sampler=va_samp,
        num_workers=max(0, nw // 2),
        pin_memory=(torch.cuda.is_available() and nw > 0),
        collate_fn=collate_avtse_batch,
    )
    return train_loader, val_loader, {
        "train_clean_clips": len(train_pool),
        "val_clean_clips": len(val_pool),
        "silent_negative_clips": len(silent_pool),
    }
