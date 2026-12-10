"""Multi-Resolution Compressed Complex STFT + 30dB Soft-Clamped SDR + CF-AVSS Silence-Aware Loss.

Synthesizes 2024-2026 AV-TSE loss advances:
  1. 30 dB soft-thresholded hybrid `0.5 * SI-SDR + 0.5 * SS-SDR` on active target speech (prevents
     arbitrary gain drift across streaming/OLA chunks while capping easy-sample gradient domination).
  2. Multi-resolution `{256, 512, 1024}` `|S|^0.3` compressed magnitude + phase-compensated RI L1.
  3. `CF-AVSS` (Oct 2026) asymmetric active over-suppression guard `ReLU(|S|^0.3 - |S_hat|^0.3)`
     preventing silence penalties from amputating quiet consonants/plosives.
  4. Non-negative smooth log-energy soft-floor silent suppression (`-35 dB` relative floor) + `25Hz` pVAD BCE.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class MultiResSilenceAwareAVTSELoss(nn.Module):
    """Unified multi-resolution silence-suppressing objective for Offline Large & Causal Streaming AV-TSE."""

    def __init__(
        self,
        *,
        stft_weight: float = 0.60,
        stft_compress_exp: float = 0.30,
        over_suppress_weight: float = 0.35,
        silent_weight: float = 0.08,
        silent_soft_floor: float = 3.1622776e-4,  # -35 dB relative energy floor
        pvad_bce_weight: float = 0.25,
        vis_rel_bce_weight: float = 0.20,
        sdr_max_db: float = 30.0,
    ) -> None:
        super().__init__()
        self.stft_weight = float(stft_weight)
        self.c_exp = float(stft_compress_exp)
        self.over_suppress_weight = float(over_suppress_weight)
        self.silent_weight = float(silent_weight)
        self.silent_soft_floor = float(silent_soft_floor)
        self.pvad_bce_weight = float(pvad_bce_weight)
        self.vis_rel_bce_weight = float(vis_rel_bce_weight)
        self.tau_max = float(10.0 ** (-float(sdr_max_db) / 10.0))
        self.resolutions = ((256, 64, 256), (512, 160, 400), (1024, 256, 1024))
        for n_fft, _, win in self.resolutions:
            self.register_buffer(f"win_{n_fft}", torch.hann_window(win), persistent=False)

    def _compressed_stft(self, wav: torch.Tensor, n_fft: int, hop: int, win_len: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        w = getattr(self, f"win_{n_fft}").to(device=wav.device, dtype=torch.float32)
        spec = torch.stft(wav, n_fft=n_fft, hop_length=hop, win_length=win_len, window=w, center=True, return_complex=True)
        mag_sq = spec.real.pow(2) + spec.imag.pow(2)
        mag = torch.sqrt(mag_sq + 1e-12)
        mag_c = mag.pow(self.c_exp)
        scale = mag_c / (mag + 1e-8)
        return mag_c, spec.real * scale, spec.imag * scale

    def forward(
        self,
        est_audio: torch.Tensor,
        target_audio: torch.Tensor,
        mixture_audio: torch.Tensor,
        target_pvad_25hz: torch.Tensor,
        *,
        pred_pvad_logits_25hz: torch.Tensor | None = None,
        pred_vis_rel_logits_25hz: torch.Tensor | None = None,
        occlusion_severity_25hz: torch.Tensor | None = None,
        valid_frames_25hz: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        with torch.amp.autocast(device_type=est_audio.device.type, enabled=False):
            B, T_f = target_pvad_25hz.shape
            n_samp = min(est_audio.shape[-1], target_audio.shape[-1], T_f * 640)
            est = est_audio[:, :n_samp].float()
            tar = target_audio[:, :n_samp].float()
            mix = mixture_audio[:, :n_samp].float()
            pvad = target_pvad_25hz.float()

            if valid_frames_25hz is not None:
                f_idx = torch.arange(T_f, device=est.device).unsqueeze(0)
                v_mask_25 = (f_idx < valid_frames_25hz.to(est.device).unsqueeze(1)).float()
            else:
                v_mask_25 = torch.ones_like(pvad)
            v_16k = v_mask_25.repeat_interleave(640, dim=1)[:, :n_samp]
            act_16k = (pvad >= 0.5).float().repeat_interleave(640, dim=1)[:, :n_samp] * v_16k
            sil_16k = (pvad < 0.5).float().repeat_interleave(640, dim=1)[:, :n_samp] * v_16k

            # 1. 30 dB soft-clamped hybrid SI-SDR + SS-SDR on active speech frames
            sdr_list: list[torch.Tensor] = []
            sil_list: list[torch.Tensor] = []
            for b in range(B):
                am = act_16k[b]
                if am.sum() > 640.0:
                    s = tar[b] * am
                    sh = est[b] * am
                    e_s = s.pow(2).sum()
                    if e_s > 1e-6:
                        alpha = (sh * s).sum() / (e_s + 1e-8)
                        s_proj = alpha * s
                        e_proj = s_proj.pow(2).sum() + 1e-8
                        err_si = (sh - s_proj).pow(2).sum()
                        err_ss = (sh - s).pow(2).sum()
                        si_sdr = 10.0 * torch.log10((e_proj + 1e-8) / (err_si + self.tau_max * e_proj + 1e-8))
                        ss_sdr = 10.0 * torch.log10((e_s + 1e-8) / (err_ss + self.tau_max * e_s + 1e-8))
                        sdr_list.append(-(0.5 * si_sdr + 0.5 * ss_sdr))
                sm = sil_16k[b]
                if sm.sum() > 640.0:
                    n_sm = sm.sum().clamp_min(1.0)
                    e_est_sil = (est[b] * sm).pow(2).sum() / n_sm
                    e_mix_sil = (mix[b] * sm).pow(2).sum() / n_sm
                    floor_e = self.silent_soft_floor * e_mix_sil + 1e-8
                    sil_list.append(10.0 * torch.log10((e_est_sil + floor_e) / floor_e))

            loss_sdr = torch.stack(sdr_list).mean() if sdr_list else est.new_zeros(())
            loss_sil = torch.stack(sil_list).mean() if sil_list else est.new_zeros(())

            # 2. Multi-resolution compressed STFT + CF-AVSS active over-suppression penalty
            est_v = est * v_16k
            tar_v = tar * v_16k
            stft_acc = est.new_zeros(())
            over_acc = est.new_zeros(())
            for n_fft, hop, win_len in self.resolutions:
                m_e, r_e, i_e = self._compressed_stft(est_v, n_fft, hop, win_len)
                m_t, r_t, i_t = self._compressed_stft(tar_v, n_fft, hop, win_len)
                stft_acc = stft_acc + 0.5 * F.l1_loss(m_e, m_t) + 0.5 * (F.l1_loss(r_e, r_t) + F.l1_loss(i_e, i_t))
                if hop == 160:
                    act_stft = F.interpolate(
                        ((pvad >= 0.5).float() * v_mask_25).unsqueeze(1), size=m_t.shape[-1], mode="nearest"
                    )
                    denom_act = (act_stft.sum() * m_t.shape[1]).clamp_min(1.0)
                    over_acc = (F.relu(m_t - m_e) * act_stft).sum() / denom_act
            loss_stft = stft_acc / float(len(self.resolutions))

            # 3. Auxiliary 25Hz multimodal pVAD BCE
            if pred_pvad_logits_25hz is not None:
                bce_raw = F.binary_cross_entropy_with_logits(pred_pvad_logits_25hz.float(), pvad, reduction="none")
                loss_pvad = (bce_raw * v_mask_25).sum() / v_mask_25.sum().clamp_min(1.0)
            else:
                loss_pvad = est.new_zeros(())

            if pred_vis_rel_logits_25hz is not None and occlusion_severity_25hz is not None:
                y_vis = (1.0 - occlusion_severity_25hz.float().clamp(0.0, 1.0))
                vrel_raw = F.binary_cross_entropy_with_logits(pred_vis_rel_logits_25hz.float(), y_vis, reduction="none")
                loss_vis_rel = (vrel_raw * v_mask_25).sum() / v_mask_25.sum().clamp_min(1.0)
            else:
                loss_vis_rel = est.new_zeros(())

            total = (
                loss_sdr
                + self.stft_weight * loss_stft
                + self.over_suppress_weight * over_acc
                + self.silent_weight * loss_sil
                + self.pvad_bce_weight * loss_pvad
                + self.vis_rel_bce_weight * loss_vis_rel
            )
            return {
                "loss": total,
                "loss_active_sdr": loss_sdr.detach(),
                "loss_active_stft": loss_stft.detach(),
                "loss_over_suppress": over_acc.detach(),
                "loss_silent_energy": loss_sil.detach(),
                "loss_pvad_bce": loss_pvad.detach(),
                "loss_vis_rel_bce": loss_vis_rel.detach(),
            }
