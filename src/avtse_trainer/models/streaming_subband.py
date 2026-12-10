"""Model B (`Streaming` / `Small` Low-Latency SOTA): `CausalAVSubbandStreamNet`.

Strictly causal zero-lookahead architecture (`10.0 ms` WOLA STFT synthesis delay, `20.0 ms` audio
framing, `50.0 ms` 25fps-locked bimodal latency, `<= 100 ms` REAL-TSE 2026 online track compliant)
with exact (`< 1e-6`) equivalence between batch `forward()` and stateful `step_40ms()` execution.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from avtse_trainer.config import TrainerConfig
from avtse_trainer.models.causal_wola_stft import CausalWOLASTFT
from avtse_trainer.models.erb_bandsplit import (
    FeatureRMSNorm,
    PsychoacousticERBBandSplit,
    UnboundedGLUCRMHead,
)
from avtse_trainer.models.speaker_memory import CausalPinnedSpeakerMemory, apply_training_post_lock_visual_mask
from avtse_trainer.models.visual_frontend import DualStreamVisualFrontend


@dataclass
class StreamingState:
    """Complete recurrent & ring-buffer state for frame-by-frame (`40.0 ms`) causal inference."""

    ana_cache: torch.Tensor
    syn_cache: torch.Tensor
    vis_caches: list[torch.Tensor]
    early_states: list[tuple[torch.Tensor, torch.Tensor]]
    late_states: list[tuple[torch.Tensor, torch.Tensor]]
    mem_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor]


class CausalSubbandGridBlock(nn.Module):
    """Causal ERB Sub-Band Block: Intra-Band BiGRU + Causal Uni-GRU + Left-Padded ConvSwiGLU + FiLM."""

    def __init__(self, emb_dim: int, hidden_dim: int, vis_dim: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.emb_dim = int(emb_dim)
        self.hidden_dim = int(hidden_dim)
        self.ffn_hidden = int(emb_dim * 2)
        self.pad_left = 2  # kernel_size = 3 causal depthwise conv

        self.band_norm = FeatureRMSNorm(self.emb_dim)
        self.band_gru = nn.GRU(self.emb_dim, self.hidden_dim, batch_first=True, bidirectional=True)
        self.band_proj = nn.Linear(self.hidden_dim * 2, self.emb_dim)

        self.time_norm = FeatureRMSNorm(self.emb_dim)
        self.time_gru = nn.GRU(self.emb_dim, self.hidden_dim, batch_first=True, bidirectional=False)
        self.time_proj = nn.Linear(self.hidden_dim, self.emb_dim)

        self.ffn_norm = FeatureRMSNorm(self.emb_dim)
        self.ffn_in = nn.Linear(self.emb_dim, self.ffn_hidden * 2)
        self.ffn_dw = nn.Conv1d(
            self.ffn_hidden * 2, self.ffn_hidden * 2, kernel_size=3, groups=self.ffn_hidden * 2
        )
        self.ffn_out = nn.Linear(self.ffn_hidden, self.emb_dim)
        self.drop = nn.Dropout(dropout)
        self.vis_film = nn.Linear(vis_dim, self.emb_dim * 3)

    def init_state(self, batch_size: int, n_bands: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        bk = batch_size * n_bands
        h_gru = torch.zeros((1, bk, self.hidden_dim), device=device, dtype=dtype)
        c_conv = torch.zeros((bk, self.ffn_hidden * 2, self.pad_left), device=device, dtype=dtype)
        return h_gru, c_conv

    def forward(
        self,
        x_bctk: torch.Tensor,
        vis_100hz: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, C, T, K = x_bctk.shape
        if state is None:
            h_in, c_in = self.init_state(B, K, x_bctk.device, x_bctk.dtype)
        else:
            h_in, c_in = state

        fb = x_bctk.permute(0, 2, 3, 1).reshape(B * T, K, C)
        g_band, _ = self.band_gru(self.band_norm(fb))
        fb = fb + self.drop(self.band_proj(g_band))

        tb = fb.view(B, T, K, C).permute(0, 2, 1, 3).reshape(B * K, T, C)
        g_time, h_out = self.time_gru(self.time_norm(tb), h_in)
        tb = tb + self.drop(self.time_proj(g_time))

        pre = self.ffn_in(self.ffn_norm(tb)).transpose(1, 2)  # (BK, 2*Hf, T)
        cat_conv = torch.cat([c_in, pre], dim=-1)
        c_out = cat_conv[:, :, -self.pad_left :].contiguous()
        u, v = self.ffn_dw(cat_conv).transpose(1, 2).chunk(2, dim=-1)
        tb = tb + self.drop(self.ffn_out(F.silu(u) * v))

        out = tb.view(B, K, T, C).permute(0, 3, 2, 1).contiguous()
        gamma, beta, gate = self.vis_film(vis_100hz).chunk(3, dim=-1)
        mod = (1.0 + 0.5 * torch.tanh(gamma.transpose(1, 2).unsqueeze(-1))) * out + beta.transpose(1, 2).unsqueeze(-1)
        out = out + torch.sigmoid(gate.transpose(1, 2).unsqueeze(-1)) * (mod - out)
        return out, (h_out, c_out)


class CausalAVSubbandStreamNet(nn.Module):
    """Low-Latency Strictly Causal Streaming AV-TSE Model (`Streaming` / `Small` Edition)."""

    arch_name: str = "causal_av_subband_stream"
    is_causal_streaming: bool = True

    def __init__(self, cfg: TrainerConfig) -> None:
        super().__init__()
        self.hop_length = int(cfg.get("separator.hop_length", 160))
        self.n_fft = int(cfg.get("separator.n_fft", 320))
        if self.n_fft != 2 * self.hop_length:
            self.n_fft = 2 * self.hop_length
        self.win_length = self.n_fft
        self.n_bands = int(cfg.get("separator.n_erb_bands", 36))
        self.emb_dim = int(cfg.get("separator.emb_dim", 64))
        self.num_blocks = int(cfg.get("separator.num_blocks", 4))
        hidden_dim = int(cfg.get("separator.lstm_hidden", 128))
        drop = float(cfg.get("separator.dropout", 0.05))
        self.fused_vis_dim = int(cfg.get("visual.fused_dim", 192))
        face_dim = int(cfg.get("visual.face_dim", 128))

        self.wola = CausalWOLASTFT(n_fft=self.n_fft, hop_length=self.hop_length)
        self.visual_frontend = DualStreamVisualFrontend(
            mode="causal_dual_student",
            avhubert_ckpt_path=cfg.get("visual.avhubert_ckpt_path") or None,
            avhubert_output_layer=cfg.get("visual.avhubert_output_layer", 18),
            face_dim=face_dim,
            fused_dim=self.fused_vis_dim,
        )
        self.erb_split = PsychoacousticERBBandSplit(self.n_fft, self.n_bands, self.emb_dim)
        split_b = max(1, self.num_blocks // 2)
        self.early_blocks = nn.ModuleList(
            [CausalSubbandGridBlock(self.emb_dim, hidden_dim, self.fused_vis_dim, drop) for _ in range(split_b)]
        )
        self.aud_25hz_pool = nn.Linear(self.emb_dim, 96)
        self.multimodal_pvad_head = nn.Sequential(
            nn.Linear(96 + self.fused_vis_dim + 4, 96),
            nn.GELU(),
            nn.Linear(96, 1),
        )
        self.speaker_memory = CausalPinnedSpeakerMemory(
            96,
            momentum=float(cfg.get("separator.memory_ema_momentum", 0.94)),
            open_pvad=float(cfg.get("separator.memory_open_pvad", 0.65)),
            min_vis=0.40,
            min_cos=0.30,
        )
        self.mem_to_grid = nn.Linear(96, self.emb_dim)
        self.late_blocks = nn.ModuleList(
            [
                CausalSubbandGridBlock(self.emb_dim, hidden_dim, self.fused_vis_dim, drop)
                for _ in range(self.num_blocks - split_b)
            ]
        )
        self.decoder = UnboundedGLUCRMHead(self.n_fft, self.n_bands, self.emb_dim)

    def latency_report(self) -> dict[str, float | str]:
        wola_ms = 1000.0 * float(self.hop_length) / 16000.0
        frame_ms = 1000.0 * float(self.n_fft) / 16000.0
        return {
            "edition": "Streaming / Small (Strictly Causal Low-Latency SOTA)",
            "arch": self.arch_name,
            "causal_streaming": 1.0,
            "wola_delay_ms": wola_ms,                     # 10.0 ms (160 samples)
            "audio_analysis_window_ms": frame_ms,         # 20.0 ms (320 samples = 10ms past + 10ms hop)
            "video_frame_stride_ms": 40.0,                # 25fps frame period
            "bimodal_chunk_latency_ms": 40.0 + wola_ms,   # 50.0 ms (<= 100ms REAL-TSE 2026 limit)
        }

    def init_streaming_state(
        self,
        batch_size: int = 1,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
        initial_speaker_memory: torch.Tensor | None = None,
    ) -> StreamingState:
        dev = device or next(self.parameters()).device
        ana, syn = self.wola.init_caches(batch_size, dev)
        assert self.visual_frontend.causal_student is not None
        vc = self.visual_frontend.causal_student.init_caches(batch_size, dev, dtype)
        es = [blk.init_state(batch_size, self.n_bands, dev, dtype) for blk in self.early_blocks]
        ls = [blk.init_state(batch_size, self.n_bands, dev, dtype) for blk in self.late_blocks]
        ms = self.speaker_memory.init_state(batch_size, dev, dtype, initial_speaker_memory)
        return StreamingState(ana, syn, vc, es, ls, ms)

    def _apply_mask_ri(
        self, sr_in: torch.Tensor, si_in: torch.Tensor, crm_ri: torch.Tensor, res_ri: torch.Tensor, pvad_100hz: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        p = pvad_100hz.view(crm_ri.shape[0], 1, crm_ri.shape[2], 1)
        crm_g = (crm_ri * (0.15 + 0.85 * p)).float()
        res_g = (res_ri * p).float()
        sr_f, si_f = sr_in.float(), si_in.float()
        er = sr_f * crm_g[:, 0] - si_f * crm_g[:, 1] + res_g[:, 0]
        ei = sr_f * crm_g[:, 1] + si_f * crm_g[:, 0] + res_g[:, 1]
        return er, ei

    def forward(
        self,
        mixture_audio: torch.Tensor,
        target_video: torch.Tensor,
        *,
        valid_frames_25hz: torch.Tensor | None = None,
        initial_speaker_memory: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        B, T_f = target_video.shape[:2]
        n_samples = T_f * 640
        mix_wav = mixture_audio[:, :n_samples]

        vis_out = self.visual_frontend(target_video, valid_frames_25hz=valid_frames_25hz)
        vis_raw = vis_out["visual_feat_25hz"]
        vis_pvad_prior = vis_out["visual_pvad_logits_25hz"]
        c_vis = vis_out["vis_prior_25hz"]
        if self.training:
            vis_raw, c_vis = apply_training_post_lock_visual_mask(vis_raw, c_vis, mask_prob=0.30)
        vis_25hz = vis_raw * c_vis.unsqueeze(-1)
        vis_100hz = vis_25hz.repeat_interleave(4, dim=1)

        with torch.amp.autocast(device_type=mix_wav.device.type, enabled=False):
            spec_re, spec_im = self.wola.analyze_batch_ri(mix_wav.float())
            spec_ri = torch.stack([spec_re, spec_im], dim=1)

        grid = self.erb_split(spec_ri.to(dtype=vis_25hz.dtype))
        for blk in self.early_blocks:
            grid, _ = blk(grid, vis_100hz)

        pooled_25hz = grid.mean(dim=-1).view(B, self.emb_dim, T_f, 4).mean(dim=-1).transpose(1, 2)
        aud_desc_25hz = F.gelu(self.aud_25hz_pool(pooled_25hz))

        st_mem = self.speaker_memory.init_state(B, aud_desc_25hz.device, aud_desc_25hz.dtype, initial_speaker_memory)
        pvad_l_list, pvad_p_list, mem_mods = [], [], []
        updated_memory = st_mem[0]
        for t in range(T_f):
            a_t = aud_desc_25hz[:, t : t + 1]
            v_t = vis_25hz[:, t : t + 1]
            vp_t = (vis_pvad_prior[:, t : t + 1] * c_vis[:, t : t + 1]).unsqueeze(-1)
            cv_t = c_vis[:, t : t + 1].unsqueeze(-1)
            cos_t, hp_t = self.speaker_memory.query_step_affinity(a_t, st_mem)
            pl_t = self.multimodal_pvad_head(torch.cat([a_t, v_t, vp_t, cv_t, cos_t.unsqueeze(1), hp_t.unsqueeze(1)], dim=-1)).squeeze(-1)
            pp_t = torch.sigmoid(pl_t)
            m_t, updated_memory, st_mem = self.speaker_memory.forward_step(a_t, pp_t, c_vis[:, t : t + 1], st_mem)
            pvad_l_list.append(pl_t)
            pvad_p_list.append(pp_t)
            mem_mods.append(m_t)

        pvad_logits_25hz = torch.cat(pvad_l_list, dim=1)
        pvad_prob_25hz = torch.cat(pvad_p_list, dim=1)
        mem_mod_25hz = torch.cat(mem_mods, dim=1)
        grid = grid + self.mem_to_grid(mem_mod_25hz).repeat_interleave(4, dim=1).transpose(1, 2).unsqueeze(-1)

        for blk in self.late_blocks:
            grid, _ = blk(grid, vis_100hz)

        crm_ri, res_ri = self.decoder(grid)
        pvad_100hz = pvad_prob_25hz.repeat_interleave(4, dim=1)
        with torch.amp.autocast(device_type=mix_wav.device.type, enabled=False):
            er, ei = self._apply_mask_ri(spec_re, spec_im, crm_ri, res_ri, pvad_100hz)
            est_aligned, est_streaming = self.wola.synthesize_batch_ri(er, ei)

        return {
            "est_audio": est_aligned,
            "est_audio_streaming": est_streaming,
            "pvad_logits_25hz": pvad_logits_25hz.float(),
            "pvad_prob_25hz": pvad_prob_25hz.float(),
            "vis_rel_logits_25hz": vis_out["vis_rel_logits_25hz"].float(),
            "vis_prior_25hz": c_vis.float(),
            "lip_gate_alpha_25hz": vis_out["lip_gate_alpha_25hz"].float(),
            "distill_loss": vis_out["distill_loss"].float(),
            "speaker_memory": updated_memory.detach(),
        }

    def step_40ms(
        self,
        audio_b640: torch.Tensor,
        video_b1chw: torch.Tensor,
        state: StreamingState,
    ) -> tuple[dict[str, torch.Tensor], StreamingState]:
        B = audio_b640.shape[0]
        assert self.visual_frontend.causal_student is not None
        vis_out, new_vc = self.visual_frontend.causal_student.forward_step(video_b1chw, state.vis_caches)
        c_vis_1 = vis_out["vis_prior_25hz"]
        vis_1 = vis_out["visual_feat_25hz"] * c_vis_1.unsqueeze(-1)
        vis_pvad_1 = vis_out["visual_pvad_logits_25hz"] * c_vis_1
        vis_4 = vis_1.repeat_interleave(4, dim=1)

        with torch.amp.autocast(device_type=audio_b640.device.type, enabled=False):
            spec_re_4, spec_im_4, new_ana = self.wola.analyze_step_ri(audio_b640.float(), state.ana_cache)
            spec_ri_4 = torch.stack([spec_re_4, spec_im_4], dim=1)

        grid = self.erb_split(spec_ri_4.to(dtype=vis_1.dtype))
        new_es: list[tuple[torch.Tensor, torch.Tensor]] = []
        for blk, st in zip(self.early_blocks, state.early_states):
            grid, nst = blk(grid, vis_4, state=st)
            new_es.append(nst)

        pooled_1 = grid.mean(dim=-1).view(B, self.emb_dim, 1, 4).mean(dim=-1).transpose(1, 2)
        aud_1 = F.gelu(self.aud_25hz_pool(pooled_1))
        cos_1, hp_1 = self.speaker_memory.query_step_affinity(aud_1, state.mem_state)
        pvad_logit_1 = self.multimodal_pvad_head(
            torch.cat([aud_1, vis_1, vis_pvad_1.unsqueeze(-1), c_vis_1.unsqueeze(-1), cos_1.unsqueeze(1), hp_1.unsqueeze(1)], dim=-1)
        ).squeeze(-1)
        pvad_prob_1 = torch.sigmoid(pvad_logit_1)

        mem_mod_1, proto, new_ms = self.speaker_memory.forward_step(aud_1, pvad_prob_1, c_vis_1, state.mem_state)
        grid = grid + self.mem_to_grid(mem_mod_1).repeat_interleave(4, dim=1).transpose(1, 2).unsqueeze(-1)

        new_ls: list[tuple[torch.Tensor, torch.Tensor]] = []
        for blk, st in zip(self.late_blocks, state.late_states):
            grid, nst = blk(grid, vis_4, state=st)
            new_ls.append(nst)

        crm_4, res_4 = self.decoder(grid)
        pvad_4 = pvad_prob_1.repeat_interleave(4, dim=1)
        with torch.amp.autocast(device_type=audio_b640.device.type, enabled=False):
            er_4, ei_4 = self._apply_mask_ri(spec_re_4, spec_im_4, crm_4, res_4, pvad_4)
            wav_640, new_syn = self.wola.synthesize_step_ri(er_4, ei_4, state.syn_cache)

        new_state = StreamingState(new_ana, new_syn, new_vc, new_es, new_ls, new_ms)
        return (
            {
                "est_audio_chunk_640": wav_640,
                "pvad_prob_25hz": pvad_prob_1.float(),
                "pvad_logits_25hz": pvad_logit_1.float(),
                "vis_prior_25hz": c_vis_1.float(),
                "speaker_memory": proto.detach(),
            },
            new_state,
        )
