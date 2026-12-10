# `avtse-trainer` v2.0 — Dual-Edition Long-Form Silence-Suppressing Audio-Visual Target Speaker Extraction

Production PyTorch 2.x training, strictly-causal streaming inference, perturbation-causality verification, and 4-regime (`SQ / SS / QS / QQ`) benchmarking framework for **Long-Form Audio-Visual Target Speaker Extraction (AV-TSE)** paired with `avtse-data-engine`.

Synthesizing 2022–2026 SOTA literature (`TF-GridNet`, `TF-Locoformer`, `BS-RoFormer`, `TIGER`, `Dolphin`, `Falcon`, `Swift-Net`, `CF-AVSS`, `FLARE`, `EvoTSE`, `USEV/USED`, and `REAL-TSE 2026`), `avtse-trainer` provides **two distinct production models** sharing one unified data, multi-resolution loss, and evaluation engine:

| Dimension | Offline Large SOTA (`AVRoGridNetLarge`) | Causal Streaming SOTA (`CausalAVSubbandStreamNet`) |
| :--- | :--- | :--- |
| **Config Arch Key** | `model.arch: "av_rogridnet_large"` (`configs/large_a800.yaml`) | `model.arch: "causal_av_subband_stream"` (`configs/streaming_a800.yaml`) |
| **Visual Frontend** | Zero-Fairseq `AV-HuBERT Large` 24-layer SUPERB normalized weighted sum + Rank-8 `LoRA` (`88x88` lip) + `112x112` Full-Face ConvNeXt-BiTCN + occlusion gate | Frame-causal Dual `112x112` Face + `88x88` Lip 2D-ConvNeXt + Left-Padded Dilated TCN Student (online `AV-HuBERT Large` `L1+Cos` distillation, **`0` teacher params at deploy**) |
| **STFT / Framing** | `N_fft=512 (32ms)`, `win=400 (25ms)`, `hop=160 (10ms)`, `center=True` | Zero-lookahead Half-Sine $\sqrt{\mathrm{Hann}}$ WOLA: `W=320 (20.0ms)`, `H=160 (10.0ms)`, `center=False` left-pad `160` |
| **Psychoacoustic Split** | 48-band Glasberg & Moore (1990) ERB split (`F=257 -> K=48`, `C=96`) | 36-band Glasberg & Moore (1990) ERB split (`F=161 -> K=36`, `C=64`) |
| **T-F Backbone** | 6 Tri-Path `RoPE-GridNet-Locoformer` blocks (Intra-Band BiGRU + 1D-RoPE MHSA + ConvSwiGLU, Inter-Frame Macaron ConvSwiGLU + 1D-RoPE MHSA, Cross-Modal FiLM) | 4 Strictly Causal `Grid-GRU-ConvSwiGLU` blocks (Intra-Band BiGRU, Inter-Frame Uni-Directional GRU + Left-Padded `k=3` Depthwise ConvSwiGLU, Zero-Order Hold FiLM) |
| **Anti-Drift Speaker Memory** | `BidirectionalVerifiedSpeakerMemory`: global `pVAD & vis_prior` prototype + 2nd-pass `EvoTSE` cosine verification (`cos >= 0.35`) | `CausalPinnedSpeakerMemory`: step-causal `pVAD & vis_prior & cos(e_t, m_init) >= 0.30` gate + `50%` initial-anchor residual pinning (`0.5 * m_init + 0.5 * m_ema`) |
| **Complex Mask Decoder** | `UnboundedGLUCRMHead` (`M_glu * X + g_t * R`) + `float32` post-iSTFT consistency | `UnboundedGLUCRMHead` (`M_glu * X + g_t * R`) + `float32` causal WOLA synthesis |
| **Algorithmic Latency** | `16.0 s` bidirectional window (`8.0 s` Half-Hann OLA hop) | **`10.0 ms` WOLA synthesis delay** / **`20.0 ms` audio window** / **`50.0 ms` 25fps bimodal frame-locked latency** (`<= 100 ms` `REAL-TSE 2026` compliant) |

## Deep Research & 4-Round Critical Self-Reflection (`docs/`)

All architectural decisions were derived from an 8-track 2022–2026 literature survey and 4 structured rounds of critical self-reflection documented in `docs/`:
- [`docs/01_SOTA_SURVEY_2022_2026.md`](docs/01_SOTA_SURVEY_2022_2026.md): Exhaustive survey across Offline T-F Separators, Low-Latency Causal Streaming AV-TSE, Visual Foundation Backbones & Distillation, Silence-Aware Objectives, Anti-Drift Speaker Memory, and 4-Regime Evaluation Protocols.
- [`docs/02_FOUR_ROUND_CRITICAL_REFLECTION.md`](docs/02_FOUR_ROUND_CRITICAL_REFLECTION.md): Four iterative rounds auditing hidden future-leakage bugs (`center=True` STFT `+16 ms`, `mode="linear"` visual upsampling `+40 ms`), bounded `tanh` CRM destructive-interference clipping, `EvoTSE` speaker memory poisoning, and composite selection sign alignment.
- [`docs/03_LARGE_AND_STREAMING_ARCHITECTURES.md`](docs/03_LARGE_AND_STREAMING_ARCHITECTURES.md): Complete tensor shapes, causal WOLA latency proof, ERB sub-band layout, and loss equations.

## Multi-Resolution `CF-AVSS` Silence-Aware Objective (`MultiResSilenceAwareAVTSELoss`)

All STFT/iSTFT and loss computations execute in explicit `float32` (`autocast(enabled=False)` for `cuFFT` stability under `bfloat16` AMP):
1. **30 dB Soft-Clamped Hybrid `0.5 * SI-SDR + 0.5 * SS-SDR`** on active target frames ($\tau = 10^{-3}$), stabilizing waveform amplitude across OLA/streaming chunks while preventing easy samples from dominating gradients.
2. **Multi-Resolution Power-Law Compressed Complex STFT (`{256, 512, 1024}`)** ($|S|^{0.3}$ magnitude + phase-compensated complex RI L1).
3. **`CF-AVSS` (Oct 2026) Asymmetric Active Over-Suppression Guard**: $\mathcal{L}_{\mathrm{over}} = \mathrm{mean}(\max(0, |S|^{0.3} - |\hat{S}|^{0.3}))$ on active speech frames, preventing aggressive silence suppression from clipping quiet consonants/plosives.
4. **Smooth Log-Energy Soft-Floor Silent Suppression** (`-35 dB` relative floor on `QS / QQ` frames) + **`25Hz` Multimodal `pVAD` BCE** + **Online Frozen `AV-HuBERT` `L1 + Cosine` Distillation**.

## Training, Causal Streaming Inference & 4-Regime Benchmarking CLI

```bash
# 1. Train Offline Large SOTA (`AVRoGridNetLarge`) on Dual A800 GPUs
torchrun --nproc_per_node=2 -m avtse_trainer.cli --config configs/large_a800.yaml
# or single-GPU / custom config:
avtse-train --config configs/large_a800.yaml

# 2. Train Low-Latency Causal Streaming SOTA (`CausalAVSubbandStreamNet`, online AV-HuBERT distillation)
avtse-train --config configs/streaming_a800.yaml

# 3. Full Reproducible 4-Regime (SQ/SS/QS/QQ) + SI-SDR/STOI/ESTOI/DNSMOS/ReDimNet2 + Latency/RTF/Causality Benchmark
avtse-benchmark --config configs/large_a800.yaml --checkpoint /path/to/best.pt --out-json benchmark_large.json
avtse-benchmark --config configs/streaming_a800.yaml --checkpoint /path/to/best.pt --out-json benchmark_streaming.json

# 4. Run All 28 Causality Perturbation, 40ms Step-Equivalence, WOLA, ERB & Multi-Res Loss Unit Tests
ruff check src tests
pytest -v
```
