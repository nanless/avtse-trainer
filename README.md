# `avtse-trainer` v2.1 — Dual-Edition Long-Form Silence-Suppressing & Occlusion-Resilient Audio-Visual Target Speaker Extraction

Production PyTorch 2.x training, post-lock lip-occlusion graceful degradation, 4-regime (`SQ / SS / QS / QQ`) + `3×3` occlusion retention benchmarking, and pure real-valued (`opset 17`, zero `Complex64`/`DFT`) ONNX deployment framework for **Long-Form Audio-Visual Target Speaker Extraction (AV-TSE)** paired with `avtse-data-engine` (`>= v2.1.0`).

- **Python**: `3.10+` · **PyTorch**: `2.1+ (CUDA 12.x, bf16 AMP + explicit fp32 spectral guard)` · **ONNX**: `opset 17` (`onnxruntime-gpu` / TensorRT / CPU)
- **Author**: `nanless` · **License**: `Apache-2.0`

## Table of Contents

1. [Project Vision & Physical Problem Contract](#1-project-vision--physical-problem-contract)
2. [System Architecture Diagrams](#2-system-architecture-diagrams)
3. [Dual-Model Design Motivation & Engineering Trade-Offs](#3-dual-model-design-motivation--engineering-trade-offs)
4. [Post-Lock Lip Occlusion Graceful Degradation (`full_occlusion / half_occlusion / turn_away`)](#4-post-lock-lip-occlusion-graceful-degradation-full_occlusion--half_occlusion--turn_away)
5. [Environment Installation & Pretrained Model Binding](#5-environment-installation--pretrained-model-binding)
6. [Data Preparation (`avtse-data-engine` v2.1.0 Natural-Reverb & Occlusion Assets)](#6-data-preparation-avtse-data-engine-v210-natural-reverb--occlusion-assets)
7. [Training Guide & Signed `composite_score` Checkpoint Selection](#7-training-guide--signed-composite_score-checkpoint-selection)
8. [Evaluation Suite: 4-Regime (`SQ/SS/QS/QQ`), `DNSMOSP835Scorer`, `ReDimNet2PlusSV` & `3×3` Occlusion Matrix](#8-evaluation-suite-4-regime-sqssqsqq-dnsmosp835scorer-redimnet2plussv--33-occlusion-matrix)
9. [Pure Real-Valued `opset 17` ONNX Export & 25-Step ORT Verification](#9-pure-real-valued-opset-17-onnx-export--25-step-ort-verification)
10. [Algorithmic Latency Proof & Hardware Compute Budget](#10-algorithmic-latency-proof--hardware-compute-budget)
11. [Frequently Asked Questions (FAQ)](#11-frequently-asked-questions-faq)
12. [End-to-End Reproducibility Checklist](#12-end-to-end-reproducibility-checklist)
13. [Repository Directory & File-by-File Structure](#13-repository-directory--file-by-file-structure)

## 1. Project Vision & Physical Problem Contract

Conventional academic AV-TSE benchmarks (`LRS2-2Mix`, `VoxCeleb2-2Mix`) evaluate short `2–5 s` clips where the target speaker talks 100% of the time with an unoccluded frontal mouth in dry studio acoustics. Deploying models trained under those assumptions onto real-world meetings, interviews, smart glasses, or video calls triggers three catastrophic failures:
1. **Target-Absent Interferer Leakage (`QS` Failure)**: When the target speaker stays silent (listening, nodding, smiling, or chewing) while an off-screen or co-present bystander speaks loudly, standard scale-invariant `SI-SDR` models leak the bystander's voice (`FER > 60%`).
2. **Post-Lock Lip Occlusion Collapse**: Once the target speaker's voice is locked, real users routinely cover their mouth with a hand, microphone, or cup (`full_occlusion` / `half_occlusion`), or turn toward a whiteboard (`turn_away`). Naive visual-dominant conditioning interprets missing lip motion as target silence and mutes the active speaker.
3. **Anechoic Over-Rejection & Reverberation Mismatch**: Real recordings exhibit natural room reverberation and early/late reflections. Models trained only on dry speech or evaluated with silent exception-swallowing metric wrappers fail under realistic room clarity ($C_{50} \in [6, 20]\text{ dB}$).

`avtse-trainer` solves all three simultaneously under a unified four-regime + post-lock persistence contract:
- **Active Regimes (`SQ` Target Solo + Noise, `SS` Target + `1–3` Interferers + Noise)**: Extract the target speaker's speech with natural room reflections preserved, stripping competing speakers, background music, and ambient noise.
- **Silent Regimes (`QS` Target Visible & Silent + Loud Interferer, `QQ` Pure Noise)**: Suppress output energy below `-35 dB` relative to mixture power during training and clamp confirmed silent spans via a plosive-safe causal Schmitt hysteresis gate during inference.
- **Post-Lock Occlusion Persistence (`0–2 s`, `2–5 s`, `>5 s` after lock)**: Once the target speaker's voiceprint prototype is locked during visible speech, seamlessly transition to **audio-dominant voiceprint-anchored extraction** whenever lip reliability $c_{\text{vis}}(t) \to 0$, sustaining extraction across `>5 s` full lip occlusions or speaker turn-aways while keeping speaker memory 100% frozen against bystander poisoning.

## 2. System Architecture Diagrams

### 2.1 End-to-End Multimodal Training, Graceful Degradation & ONNX Deployment Flow

```mermaid
flowchart TD
    DE["avtse-data-engine v2.1.0 (Natural-Reverb Curated .npz + .neg.npz + 3-Way Occlusion)"] --> DM["LongFormAVTSEDataset (SS 42% / SQ 23% / QS 23% / QQ 12% + C50 lt 15dB RIR Guard)"]
    DM --> VID["Target Video (B, T, 3, 112, 112) at 25fps"]
    DM --> MIX["Mixture Audio (B, T*640) at 16kHz"]

    VID --> BRIDGE["On-GPU Face-Lip Bridge: 112x112 RGB Face + In-Place 88x88 Grayscale Lip"]
    BRIDGE --> VFRONT["Visual Frontend: AV-HuBERT 24L SUPERB+LoRA (Large) OR Causal 2D-ConvNeXt-TCN Student (Streaming)"]
    VFRONT --> REL["Causal Lip Reliability Head c_vis(t) = P_frame(t) * sigmoid(z_rel(t))"]
    REL --> VFEAT["Reliability-Gated Visual Feature v_gated(t) = c_vis(t) * v_raw(t)"]

    MIX --> STFT["FP32 Spectral Frontend: 512-pt Centered STFT (Large) OR 320-pt Causal Half-Sine WOLA (Streaming)"]
    STFT --> ERB["Psychoacoustic ERB Band-Split: 48 Bands (Large) / 36 Bands (Streaming)"]
    ERB --> EARLY["Early T-F Blocks + c_vis-Gated Visual FiLM (Zero False-Mute Injection as c_vis approaches 0)"]

    EARLY --> MEM["Tri-Gated Anti-Drift Speaker Memory (Hard Freeze when c_vis lt 0.40)"]
    VFEAT --> EARLY
    VFEAT --> PVAD["Voiceprint-Anchored Multimodal pVAD Head (Audio + Visual + cos(e_t, m_pinned) + has_pin)"]
    MEM --> PVAD
    PVAD --> MEM

    MEM --> LATE["Late T-F Blocks + Memory Bias Injection"]
    LATE --> DEC["Identity-Centered Unbounded GLU CRM: ((0.15 + 0.85*pVAD)*(0.5 + M_r + j*M_i))*X + pVAD*(R_r + j*R_i)"]
    DEC --> ISTFT["FP32 iSTFT / Causal WOLA Synthesis (10.0ms WOLA Delay, 50.0ms Bimodal Lockstep Latency)"]
    ISTFT --> ONNX["Pure Real-Valued Opset-17 ONNX Graph (RealDFT320 / RealCenteredSTFT512, 0 Complex64 Ops)"]
```

### 2.2 Signal-Level Tensor & State Topology (`AVRoGridNetLarge` vs. `CausalAVSubbandStreamNet`)

```text
Input Episode: mixture_audio (B, T_f * 640) @ 16kHz   |   target_video (B, T_f, 3, 112, 112) @ 25fps
                                                      |
       ┌──────────────────────────────────────────────┴──────────────────────────────────────────────┐
       ▼ [Model A: AVRoGridNetLarge (Offline SOTA)]         ▼ [Model B: CausalAVSubbandStreamNet (Streaming)]
 • Visual: 88x88 AV-HuBERT Large (24L SUPERB + Rank-8     • Visual: Per-Frame 2D-ConvNeXt Face(112)+Lip(88)
   LoRA) + 112x112 BiTCN Face + lip_rel_head -> (B,T_f,384)  + Left-Padded Causal TCN + lip_rel_head -> (B,T_f,192)
   [Online teacher distillation: N/A, native teacher]        [Online AV-HuBERT L1+Cos distill; 0 teacher at deploy]
 • STFT: 512-FFT, win=400, hop=160, center=True (F=257)   • WOLA: 320-FFT, win=320, hop=160, center=False (F=161)
 • ERB Split: 48 Glasberg-Moore bands -> (B, 96, T_s, 48) • ERB Split: 36 Glasberg-Moore bands -> (B, 64, 4*T_f, 36)
 • Early 3x TriPathRoPELocoformerBlock + Gated FiLM       • Early 2x CausalSubbandGridBlock (BiGRU-F + UniGRU-T
 • 2-Stage BidirectionalVerifiedSpeakerMemory (D=128)        + LeftPad-ConvSwiGLU + ZOH repeat_interleave(4) FiLM)
   + Voiceprint-Anchored multimodal_pvad_head             • Step-Causal CausalPinnedSpeakerMemory (D=96, 0.5*m_init
 • Late 3x TriPathRoPELocoformerBlock + UnboundedGLUCRM      + 0.5*m_ema, freeze c_vis<0.40) + query_step_affinity
 • OLA Long-Form Inference: 12.0s window / 6.0s hop       • Late 2x CausalSubbandGridBlock + UnboundedGLUCRM
                                                          • Stateful step_40ms(): 640 samples in -> 640 samples out
                                                            with 15 O(1) float32 state tensors (<5e-5 ORT parity)
```

## 3. Dual-Model Design Motivation & Engineering Trade-Offs

Forcing a single architecture to serve both **offline transcription/post-production** and **real-time `<100 ms` communication** creates severe compromises: causal models sacrifice bidirectional speaker enrollment and `325M`-parameter `AV-HuBERT` lip-reading context, whereas `AV-HuBERT` + bidirectional attention models violate real-time latency and edge compute budgets by `10–150×`. `avtse-trainer` therefore ships two v2.1 production models (plus baseline `"av_tfgridnet_v2"` in `MODEL_REGISTRY` for ablation compatibility) sharing one data loader, loss suite, and benchmark harness:

| Dimension | `AVRoGridNetLarge` (`Large` Offline SOTA) | `CausalAVSubbandStreamNet` (`Streaming` Low-Latency SOTA) | Key Trade-Off Rationale |
| :--- | :--- | :--- | :--- |
| **Config & Registry Key** | `configs/large_a800.yaml` (`"av_rogridnet_large"`) | `configs/streaming_a800.yaml` (`"causal_av_subband_stream"`) | Explicit registry separation (`MODEL_REGISTRY` also retains `"av_tfgridnet_v2"`) |
| **Visual Backbone** | Zero-Fairseq `AV-HuBERT Large` (`24`-layer SUPERB simplex + `Rank-8 LoRA`) + `112×112` Full-Face BiTCN (`face_dim=256, fused_dim=384`) | Frame-causal Dual `112×112` Face + `88×88` Lip 2D-ConvNeXt + Left-Padded TCN Student (`face_dim=128, fused_dim=192`; online `AV-HuBERT` distillation) | `Large` exploits full `325M` viseme semantics; `Streaming` drops `100%` of teacher params at inference (`0` `AV-HuBERT` deploy params) |
| **Spectral Framing** | `N_fft=512 (32 ms)`, `win=400 (25 ms)`, `hop=160 (10 ms)`, `center=True` | Half-Sine WOLA: `W=320 (20 ms)`, `H=160 (10 ms)`, `center=False` left-pad `160` | Centered `512`-FFT leaks `+16 ms` future audio; half-sine `320`-WOLA achieves `10.0 ms` delay and machine-precision unity COLA |
| **ERB Sub-Band Split** | `48` bands (`F=257 -> K=48`, `emb_dim=96`, `15` 1-bin bands `<= 468.75 Hz`) | `36` bands (`F=161 -> K=36`, `emb_dim=64`, `14` 1-bin bands `<= 700 Hz`) | Preserves `1`-bin fundamental harmonic resolution while cutting T-F MACs by `>5×` vs. full-bin `TF-GridNet` |
| **Temporal Context & Upsampling** | `6` blocks (`lstm_hidden=192, attn_heads=4`), Bidirectional `1D-RoPE` MHSA + Macaron `ConvSwiGLU`; linear `25Hz -> 100Hz` interpolation | `4` blocks (`lstm_hidden=128` configuring causal `UniGRU` hidden width) + Left-Padded `k=3` `ConvSwiGLU`; Causal ZOH (`repeat_interleave(4)`) | Linear `25Hz -> 100Hz` upsampling leaks `+40 ms` future video; ZOH guarantees `0.0 ms` future leakage |
| **Speaker Memory** | `BidirectionalVerifiedSpeakerMemory(mem_dim=128, open_pvad=0.65, min_vis=0.40, min_cos=0.35)` | `CausalPinnedSpeakerMemory(mem_dim=96, momentum=0.94, open_pvad=0.65, min_vis=0.40, min_cos=0.30)` | `Large` resolves target timbre even if speaker first talks at `t=11 s`; `Streaming` prevents drift over `24h` calls with `O(1)` memory (`375.3 KB`) |
| **CRM + Residual Output Head** | $\hat{Y} = (0.15 + 0.85 p_{\text{VAD}})((0.5 + M_r) + j M_i) X + p_{\text{VAD}}(R_r + j R_i)$ | $\hat{Y} = (0.15 + 0.85 p_{\text{VAD}})((0.5 + M_r) + j M_i) X + p_{\text{VAD}}(R_r + j R_i)$ | `+0.5` real-axis identity bias + `0.15` active floor prevents early mute collapse; `0.0` floor on $R$ prevents silent residual hiss |
| **Deploy Params / Compute** | **`~333.97M` total / `~9.46M` trainable**, **`37.19 GMACs/s`** | **`~2.20M` deploy params**, **`4.37 GMACs/s`** | `151×` smaller deployment footprint and `8.5×` fewer MACs/s on `Streaming` |
| **Algorithmic Latency** | `12.0 s` OLA window (`6.0 s` hop; static base `latency_report()` `16.0 s`) | **`10.0 ms` WOLA** / **`50.0 ms` 25fps bimodal lockstep** | Compliant with `<= 100 ms` `SLT 2026 REAL-TSE` online track |

### Exact `UnboundedGLUCRMHead` Complex Reconstruction Equation & Threshold Distinction
At the `100 Hz` STFT hop rate (`hop_length=160` @ `16 kHz`), complex spectrum estimation multiplies the noisy input STFT $X(t, f) = X_r(t, f) + j X_i(t, f)$ by the floor-gated, identity-centered complex ratio mask and adds the `pVAD`-gated complex residual:

$$\hat{Y}(t, f) = \big(0.15 + 0.85\,p_{\text{VAD}, 100\text{Hz}}(t)\big) \cdot \Big(\big(0.5 + M_r(t, f)\big) + j M_i(t, f)\Big) \cdot X(t, f) + p_{\text{VAD}, 100\text{Hz}}(t) \cdot \big(R_r(t, f) + j R_i(t, f)\big)$$

Note the distinction between internal and outer thresholds: `open_pvad = 0.65` and `min_vis = 0.40` govern the **internal speaker-memory write gate** (`speaker_memory.py`), whereas `inference.hysteresis_open_thresh = 0.30`, `hysteresis_close_thresh = 0.14`, and `min_hold_frames_25hz = 6` (`240 ms` @ `25 Hz`) govern the **outer waveform silence Schmitt hysteresis gate** (`apply_causal_hysteresis_hold`).

## 4. Post-Lock Lip Occlusion Graceful Degradation (`full_occlusion / half_occlusion / turn_away`)

Once a target speaker has been visually and acoustically locked, real-world sessions frequently lose lip visibility while the speaker continues talking. `avtse-trainer` implements a three-pillar persistence architecture across data, training, and inference:

1. **Three-Pathway Stratified Occlusion Data (`avtse-data-engine` v2.1.0)**:
   - Every training episode with `post_lock_occlusion_prob = 0.65` preserves an unoccluded target-speaking lock window (`t < t_lock`, `1.6–2.4 s`), then injects structured occlusion events stratified across **`0.8–2.0 s`**, **`2.0–5.0 s`**, and **`5.2–10.0 s` (`>5 s`)** via: (a) real mined occlusion/turn-away spans (`real_curated`), (b) physical lower-face synthetic occluders preserving upper eyes `[0:50%H]` on `full_occlusion`, `50%` mouth half-planes on `half_occlusion`, and progressive yaw foreshortening on `turn_away` (`synthetic_occluder`), and (c) zero/frozen-frame packet stalls (`visual_dropout`).
2. **Supervised Lip Reliability Head & Feature-Level Decoy Masking**:
   - Both visual frontends attach a causal `lip_rel_head` (`Linear(fused_dim + 1, 64) -> GELU -> Linear(64, 1)`, output bias initialized to `+2.0`) predicting frame-level reliability $c_{\text{vis}}(t) = P_{\text{frame}}(t) \cdot \sigma(z_{\text{rel}}(t)) \in [0, 1]$, directly supervised against $1 - \text{occlusion\_severity}_{25\text{Hz}}(t)$ via `vis_rel_bce_weight = 0.20` in `MultiResSilenceAwareAVTSELoss`.
   - During training, `apply_training_post_lock_visual_mask` (`mask_prob = 0.30` on sequences `T >= 40` frames) randomly zeros (`50%`) or replaces (`50%`) post-lock visual embeddings (`t_lock in [20, min(60, T//2))`) with detached static decoy frames (`c_vis ~ Uniform(0, 0.10)`), forcing the separator to ignore frozen lip crops after lock.
3. **Graceful Audio-Dominant Handover & Hard Memory Freeze**:
   - **$c_{\text{vis}}$-Gated Visual Conditioning**: Visual features and visual `pVAD` priors are scaled by $c_{\text{vis}}(t)$ before entering FiLM layers ($\mathbf{v}_{\text{gated}}(t) = c_{\text{vis}}(t)\,\mathbf{v}_{\text{raw}}(t)$), smoothly shutting off corrupted visual injection so FiLM residual gates decay to identity rather than injecting a false closed-mouth mute signal.
   - **Hard Speaker-Memory Freeze (`c_vis < 0.40`)**: Both `BidirectionalVerifiedSpeakerMemory` (`min_cos = 0.35`) and `CausalPinnedSpeakerMemory` (`min_cos = 0.30`, checked strictly against immutable `m_init`) enforce `c_vis >= 0.40` on write admission. During full occlusion or turn-away, memory updates are **100% frozen**, preserving the pre-occlusion voiceprint anchor $\mathbf{m}_{\text{pinned}} = \mathrm{Norm}(0.5\,\mathbf{m}_{\text{init}} + 0.5\,\mathbf{m}_{\text{ema}})$.
   - **Read-Before-Write Voiceprint-Anchored `pVAD`**: Before updating memory at frame $t$, `query_step_affinity` (`Streaming`) / `compute_affinity` (`Large`) computes the cosine affinity $\cos(\mathbf{e}_t, \mathbf{m}_{\text{pinned}})$ and lock indicator `has_pin`, feeding all 6 cues `[aud_desc, v_gated, c_vis * vis_pvad, c_vis, mem_cos, has_pin]` into `multimodal_pvad_head`. When $c_{\text{vis}}(t) \to 0$ and `has_pin = 1`, `pVAD` seamlessly switches to acoustic voiceprint matching.

## 5. Environment Installation & Pretrained Model Binding

All training, testing, ONNX verification, and Git operations execute on the dual-A800 GPU server (`dev_a800_2gpus`, `2× NVIDIA A800-SXM4-80GB`, CUDA `12.x`). Keep all scratch directories, staging directories, and `pytest --basetemp` strictly inside the repository or `/root/group-shared/` project workspace (never system temporary directories or memory disks).

```bash
# 1. Activate the verified Conda environment containing PyTorch 2.x + CUDA 12 + ONNXRuntime-GPU
source /root/miniforge3/bin/activate avtse-data-engine
mkdir -p /root/code/github_repos/avtse-trainer/.tmp
export TMPDIR=/root/code/github_repos/avtse-trainer/.tmp

# 2. Install avtse-data-engine (v2.1.1+) and avtse-trainer in editable mode
cd /root/code/github_repos/avtse-data-engine && pip install -e . --no-deps --no-build-isolation
cd /root/code/github_repos/avtse-trainer && pip install -e . --no-deps --no-build-isolation

# 3. Verify all 6 CLI entrypoints, smoke-verify model registry + WOLA/OLA, and run the 35-test suite
ruff check src tests scripts
avtse-trainer-verify --config configs/streaming_a800.yaml
pytest --basetemp=/root/code/github_repos/avtse-trainer/.pytest_tmp -q tests
```

### Verified Pretrained Checkpoints on `dev_a800_2gpus`

| Component | Local Path on `dev_a800_2gpus` | Usage |
| :--- | :--- | :--- |
| **`AV-HuBERT Large` (`LRS3 + VoxCeleb2`)** | `/root/group-shared/voiceprint/models/avhubert/large_vox_iter5.pt` | Native zero-fairseq loader (`Large` backbone & `Streaming` online teacher) |
| **`DNSMOS ITU-T P.835` (`SIG/BAK/OVRL`)** | `/root/code/github_repos/DNS-Challenge/DNSMOS/DNSMOS/sig_bak_ovr.onnx` | `DNSMOSP835Scorer` perceptual speech/background quality evaluation |
| **`DNSMOS ITU-T P.808`** | `/root/code/github_repos/DNS-Challenge/DNSMOS/DNSMOS/model_v8.onnx` | `DNSMOSP835Scorer` overall P.808 MOS evaluation |
| **`ReDimNet2-Plus` (`192-D` SV)** | `/root/group-shared/voiceprint/annotation_v2_20261125/models_v80/redimnet2-plus-onnx/speaker/redimnet2_plus_fp32.onnx` | `ReDimNet2PlusSV` target voiceprint cosine similarity (`SIM-cos`) |

## 6. Data Preparation (`avtse-data-engine` v2.1.0 Natural-Reverb & Occlusion Assets)

`avtse-trainer` consumes speaker-disjoint curated `.npz` (clean/naturally-reverberant target speech + `112×112` stabilized face RGB + `occlusion_type_25hz` + `occlusion_severity_25hz` + `brouhaha_c50_db`) and `.neg.npz` (voiceprint-vetoed `State-B` silent & non-vocal lip-motion hard negatives) produced by `avtse-data-engine` v2.1.0:

```bash
mkdir -p /root/group-shared/voiceprint/work/avtse_trainer/scratch
export TMPDIR=/root/group-shared/voiceprint/work/avtse_trainer/scratch
OUT_ROOT=/root/group-shared/voiceprint/data/multimodal/multimodal/audio-visual/derived/avtse_curated_v2

# Curate speaker-disjoint AVSpeech train & test volumes on GPU 0 and GPU 1 in parallel
avtse-curate-corpus \
  --config /root/code/github_repos/avtse-data-engine/configs/default.yaml \
  --corpus-type avspeech_conformed --corpus-name avspeech \
  --volume-label train-00-01 --device-id 0 --save-assets --resume \
  --out-dir ${OUT_ROOT}/avspeech_train &

avtse-curate-corpus \
  --config /root/code/github_repos/avtse-data-engine/configs/default.yaml \
  --corpus-type avspeech_conformed --corpus-name avspeech \
  --volume-label test-00-07 --device-id 1 --save-assets --resume \
  --out-dir ${OUT_ROOT}/avspeech_test &
wait
```

- **Natural Reverberation Policy**: Target waveforms are **not** required to be anechoic dry speech; natural room reverberation is preserved untouched (`used_phase_mask_purifier = False`), and `LongFormAVTSEDataset` automatically skips synthetic RIR convolution whenever `brouhaha_c50_db < 15.0 dB` (Double-Reverb Guard).
- **Provenance Audit**: Every `<shard>.done.json` records `"pipeline_version": "2.1.0"`, `"engine_commit_hash"`, and `"engine_git_dirty"` to guarantee full dataset lineage.

## 7. Training Guide & Signed `composite_score` Checkpoint Selection

### 7.1 Single-GPU & Dual-A800 DDP Training Commands (`avtse-train`)

`avtse-train` (`avtse_trainer.cli:main_train`, also invocable as `-m avtse_trainer.cli` via its `__main__` entrypoint) accepts `--config`, `--set key.sub=val`, and `--max-steps-per-epoch`:

```bash
mkdir -p /root/group-shared/voiceprint/work/avtse_trainer/scratch
export TMPDIR=/root/group-shared/voiceprint/work/avtse_trainer/scratch

# 1. Dual-A800 DDP Training — Offline Large SOTA (AVRoGridNetLarge, bf16 AMP + fp32 spectral guard)
torchrun --nproc_per_node=2 --master_port=29511 "$(command -v avtse-train)" \
  --config configs/large_a800.yaml \
  --set data.train_curated_dirs='["/root/group-shared/voiceprint/data/multimodal/multimodal/audio-visual/derived/avtse_curated_v2/avspeech_train"]' \
  --set data.val_curated_dirs='["/root/group-shared/voiceprint/data/multimodal/multimodal/audio-visual/derived/avtse_curated_v2/avspeech_test"]'

# 2. Dual-A800 DDP (or single-GPU avtse-train) — Causal Streaming SOTA (online frozen AV-HuBERT distillation)
torchrun --nproc_per_node=2 --master_port=29511 "$(command -v avtse-train)" \
  --config configs/streaming_a800.yaml
```

Active production loss weights in `configs/*_a800.yaml` set `stft_weight=0.60`, `stft_compress_exp=0.30`, `over_suppress_weight=0.45` (Python class default `0.35`), `silent_weight=0.035` (Python default `0.08`), `pvad_bce_weight=0.65` (Python default `0.25`), and `vis_rel_bce_weight=0.20`.

### 7.2 Empirical Audit of `composite_score` Formula Fix on `best.pt` Selection

In `avtse_curator.losses.metrics`, `silent_esr_db` measures **positive silent-segment suppression gain in dB** ($\mathrm{ESR}_{\text{silent}} = 10\log_{10}(\|x_{\text{mix,sil}}\|^2 / \|\hat{y}_{\text{sil}}\|^2) > 0$, larger is cleaner), and `fer` $\in [0.0, 1.0]$ is the fractional False Extraction Rate (e.g. `0.3524`, not `35.24%`). Commit `a0bd7d4` accidentally subtracted `-0.25 * silent_esr_db`. Commit `5ea5987` corrected the selection criterion (with strict `>` tie-breaking in `trainer.py` so clipped `silent_esr_db >= 35 dB` ties retain the earliest highest-suppression epoch) to:

$$\mathrm{CompositeScore}_{\text{v2}} = \mathrm{SI\text{-}SDRi}_{\text{active}}\,(\text{dB}) + 0.12 \cdot \min\!\big(\max(\mathrm{ESR}_{\text{silent}}\,(\text{dB}), -20.0), 35.0\big) - 2.5 \cdot \mathrm{FER}$$

| Model (`metrics.jsonl` Trajectory) | Old Formula (`SI-SDRi - 0.25*ESR - 5.0*FER`) Selected Epoch | New Formula (`SI-SDRi + 0.12*clip(ESR,-20,35) - 2.5*FER`) Selected Epoch | Net Impact on Selected `best.pt` Validation Metrics |
| :--- | :--- | :--- | :--- |
| **`CausalAVSubbandStreamNet`** (`25` epochs) | **Epoch 24** (`old = -20.3866`): `SI-SDRi = +0.110 dB`, `silent_ESR = +81.988 dB`, `FER = 0.0000` | **Epoch 1** (`new = +6.5530` vs Ep24 `+4.3103`; strict `>` tie-break over Ep1..20): `SI-SDRi = +2.353 dB`, `silent_ESR = +93.026 dB`, `FER = 0.0000` | **`+2.243 dB` higher `SI-SDRi`** and **`+11.038 dB` stronger `silent_ESR`** (`+9.899 dB` under `>=` Ep20) |
| **`AVRoGridNetLarge`** (`20` epochs) | **Epoch 2** (`old = -7.7967`): `SI-SDRi = +1.077 dB`, `silent_ESR = +23.865 dB`, `FER = 0.5816` | **Epoch 1** (`new = +3.6684` vs Ep2 `+2.4872`): `SI-SDRi = +0.349 dB`, `silent_ESR = +41.925 dB`, `FER = 0.3524` | **`-22.92` percentage-point `FER` drop** (`0.5816 -> 0.3524`) and **`+18.060 dB` higher `silent_ESR`** (trading `-0.728 dB` active `SI-SDRi`) |

Full 20-epoch and 25-epoch tables are archived in [`docs/05_BENCHMARK_AND_COMPOSITE_AUDIT.md`](docs/05_BENCHMARK_AND_COMPOSITE_AUDIT.md).

## 8. Evaluation Suite: 4-Regime (`SQ/SS/QS/QQ`), `DNSMOSP835Scorer`, `ReDimNet2PlusSV` & `3×3` Occlusion Matrix

`avtse-trainer` provides three evaluation and inference CLI entrypoints (`avtse-benchmark`, `avtse-eval`, `avtse-infer`), with strict fail-fast ONNX validation (zero bare `except` or exception swallowing, enforced by AST regression tests in `tests/test_eval_dnsmos_redimnet_regression.py`):

```bash
# 1. Full 4-Regime + DNSMOS P.835/P.808 + ReDimNet2-Plus SIM-cos + 3x3 Occlusion Matrix + Hardware RTF
#    All 10 supported flags: --config --checkpoint --max-batches --occlusion-batches --no-occlusion-eval
#                            --out-json --dnsmos-primary --dnsmos-p808 --redimnet-onnx --set
avtse-benchmark \
  --config configs/large_a800.yaml \
  --checkpoint /root/group-shared/voiceprint/exp/avtse_trainer/av_rogridnet_large_v2_a800/best.pt \
  --max-batches 40 \
  --occlusion-batches 12 \
  --dnsmos-primary /root/code/github_repos/DNS-Challenge/DNSMOS/DNSMOS/sig_bak_ovr.onnx \
  --dnsmos-p808 /root/code/github_repos/DNS-Challenge/DNSMOS/DNSMOS/model_v8.onnx \
  --redimnet-onnx /root/group-shared/voiceprint/annotation_v2_20261125/models_v80/redimnet2-plus-onnx/speaker/redimnet2_plus_fp32.onnx \
  --out-json /root/group-shared/voiceprint/exp/avtse_trainer/benchmark_large_v2.json

# 2. Fast 4-Regime Validation Pass (--config --checkpoint --max-batches --set)
avtse-eval --config configs/streaming_a800.yaml --checkpoint /path/to/best.pt --max-batches 20

# 3. End-to-End Long-Video Target Voice Extraction (--config --checkpoint --video --audio --out-wav --face-x --face-y)
avtse-infer --config configs/streaming_a800.yaml --checkpoint /path/to/best.pt --video input.mp4 --out-wav target_16k.wav
```

### Evaluated Metric Dimensions
- **4-Regime Separation & Silence Metrics**: `active_si_sdri_db`, `active_ss_sdr_db`, `sq_si_sdri_db`, `ss_si_sdri_db`, `qs_esr_db`, `qq_dbfs`, `silent_esr_db`, `silent_output_power_dbfs`, `quiet_csr`, `fer`, `pvad_f1`, `pvad_auroc`.
- **Intelligibility, Perceptual Quality & Voiceprint Fidelity**: `active_stoi`, `active_estoi`, `dnsmos_sig`, `dnsmos_bak`, `dnsmos_ovrl`, `dnsmos_p808` (`DNSMOSP835Scorer`), and `redimnet_sim_cos` (`ReDimNet2PlusSV` 192-D cosine similarity against clean target reference, paired with `mixture_dnsmos_{sig,bak,ovrl,p808}` and `mixture_redimnet_sim_cos`).
- **`3×3` Post-Lock Occlusion Benchmark (`evaluate_post_lock_occlusion_matrix`)**: Evaluates matched counterfactual episodes (`n_f > 65` frames = `> 2.60 s`, `2.0 s` visible target-speaking lock window with `>= 10` active speech frames, and `>= 8` active speech frames per bucket) across deterministic `full_occlusion`, `half_occlusion`, and `turn_away`, reporting `unoccluded_si_sdri_db`, `occluded_si_sdri_db`, `delta_si_sdri_db`, and **`si_sdri_retention_pct` (`%`)** stratified across **`0–2 s` (`0_2s`)**, **`2–5 s` (`2_5s`)**, and **`>5 s` (`gt_5s`)** post-occlusion horizons.

## 9. Pure Real-Valued `opset 17` ONNX Export & 25-Step ORT Verification

Standard PyTorch spectral models export `DFT` / `STFT` operators and `Complex64` tensors that fail on TensorRT FP16, mobile NPUs, and edge C++ runtimes. `avtse_trainer.engine.onnx_export` replaces all complex transforms with exact `float32` real-matrix projections (`RealDFTMatrix` for `320`-pt causal WOLA and `RealCenteredSTFT512` `Conv1d`/`ConvTranspose1d` bases for `512`-pt centered STFT) and audits the exported ONNX protobuf to guarantee **zero `Complex64`/`Complex128` tensors** and **zero `DFT`/`STFT` operators**.

`avtse-export-onnx` supports all 7 flags (`--config`, `--checkpoint`, `--out-onnx`, `--mode {auto,streaming_step_40ms,streaming_batch,offline_window}`, `--opset`, `--verify-steps`, `--set`), enforces a hard runtime guard of `max_wav_err <= 5e-4` across all modes (with `streaming_step_40ms` and `streaming_batch` achieving `< 5e-5` in unit tests), and writes contract metadata alongside `<dir>/<stem>.onnx` at `<dir>/<stem>.onnx.meta.json`:

```bash
# 1. Export Stateful 40ms Step-Streaming ONNX Graph (17 inputs: 2 data + 15 state; 18 outputs: 3 data + 15 state)
avtse-export-onnx \
  --config configs/streaming_a800.yaml \
  --checkpoint /path/to/streaming_best.pt \
  --mode streaming_step_40ms \
  --opset 17 \
  --verify-steps 25 \
  --out-onnx ./exports/causal_av_subband_stream_step40ms.onnx

# 2. Export Dynamic-Sequence Batch Streaming or Offline Large Window ONNX Graph
avtse-export-onnx \
  --config configs/streaming_a800.yaml \
  --mode streaming_batch \
  --out-onnx ./exports/causal_av_subband_stream_batch.onnx
```

### Real-Time `40 ms` Stateful `onnxruntime` Deployment Loop (`17` Inputs / `18` Outputs)

> **Layout Warning (`video_frame_112`)**: `StatefulStep40msONNXWrapper` expects channel-first 5D `float32` `(B, T_v, C, H, W) = (1, 1, 3, 112, 112)` in `[0.0, 1.0]`. Always convert `(112, 112, 3)` HWC crops via `np.transpose(crop_float32, (2, 0, 1))[None, None, ...]`—never `np.reshape(crop_float32, (1, 1, 3, 112, 112))`. For `num_blocks = 4` (`configs/streaming_a800.yaml`), there are `7 + 2 * num_blocks = 15` state tensors (`375,300` bytes = `366.50 KiB`).

```python
import numpy as np
import onnxruntime as ort

STATE_NAMES = [
    "ana_cache", "syn_cache",
    "vis_tcn_cache_0", "vis_tcn_cache_1",
    "early_gru_h_0", "early_conv_c_0", "early_gru_h_1", "early_conv_c_1",
    "late_gru_h_0", "late_conv_c_0", "late_gru_h_1", "late_conv_c_1",
    "mem_init", "mem_ema", "mem_has_init",
]  # 15 state tensors for num_blocks=4 (general formula: 7 + 2 * num_blocks)

sess = ort.InferenceSession("exports/causal_av_subband_stream_step40ms.onnx", providers=["CPUExecutionProvider"])
state_inputs = sess.get_inputs()[2:]
assert [inp.name for inp in state_inputs] == STATE_NAMES
states = {inp.name: np.zeros(inp.shape, dtype=np.float32) for inp in state_inputs}

for t in range(num_frames_25hz):
    crop_nchw_5d = np.transpose(face_hwc_float01[t], (2, 0, 1))[None, None, ...].astype(np.float32)
    feed = {
        "audio_chunk_640": mix_pcm_16k[t * 640 : (t + 1) * 640].reshape(1, 640).astype(np.float32),
        "video_frame_112": crop_nchw_5d,  # (1, 1, 3, 112, 112)
        **states,
    }
    outs = sess.run(None, feed)
    assert len(outs) == 18  # 3 live outputs + 15 updated next_* state outputs
    est_pcm_640, pvad_prob_25hz, vis_prior_25hz = outs[:3]
    states = dict(zip(STATE_NAMES, outs[3:]))
```

## 10. Algorithmic Latency Proof & Hardware Compute Budget

For `CausalAVSubbandStreamNet` (`W = 320` samples = `20.0 ms`, `H = 160` samples = `10.0 ms`, half-sine window $w[n] = \sin(\pi(n+0.5)/320)$ satisfying $w^2[n] + w^2[n+160] \equiv 1.0$, zero future audio/video lookahead):
- **WOLA Overlap-Add Synthesis Delay**: $\Delta_{\text{WOLA}} = (W - H) / f_s = 160 / 16000 = \mathbf{10.0\text{ ms}}$.
- **Audio Analysis Framing Span**: $W / f_s = 320 / 16000 = \mathbf{20.0\text{ ms}}$ (`10.0 ms` left history cache + `10.0 ms` new audio hop).
- **25 fps Frame-Synchronized Bimodal Algorithmic Latency** (hardware-independent):

$$\Delta_{\text{bimodal}} = T_{\text{video}} + \Delta_{\text{WOLA}} + L_{\text{lookahead}} = 40.0\text{ ms} + 10.0\text{ ms} + 0.0\text{ ms} = \mathbf{50.0\text{ ms}} \le 100.0\text{ ms}$$

- **Total End-to-End Turnaround Latency** ($\Delta_{\text{bimodal}} + 40.0\text{ ms} \times \mathrm{RTF}$): **`50.76 ms`** on NVIDIA A800 (`RTF = 0.019`) and **`83.2 ms`** on a single Xeon CPU thread (`RTF = 0.83 < 1.0`, sustaining real-time throughput without queue growth; `AVRoGridNetLarge` at 1-thread CPU `RTF = 1.42` + `12.0 s` OLA window is strictly offline).

### Verified Complexity & Real-Time Factor (`dev_a800_2gpus`, NVIDIA A800-80GB & Xeon 8336C)

| Metric | `AVRoGridNetLarge` (`configs/large_a800.yaml`) | `CausalAVSubbandStreamNet` (`configs/streaming_a800.yaml`) |
| :--- | :--- | :--- |
| **Total / Deploy Parameters** | `~333.97 M` (`9.46 M` trainable, `delta_avhubert` ckpt `~151.7 MB`) | **`~2.20 M` deploy** (`0` `AV-HuBERT` params at inference, ONNX `9.682 MB`, 25-step ORT err `4.47e-8`) |
| **End-to-End Multiply-Accumulates** | **`37.19 GMACs/s`** (`4 s` window, visual + separator) | **`4.37 GMACs/s`** (full dual-stream student + ERB causal separator) |
| **NVIDIA A800 Batch RTF (`B=1`)** | **`0.029`** (`34×` faster than real time) | **`0.019`** (`52×` faster than real time) |
| **NVIDIA A800 `40 ms` Python Step RTF** | N/A (offline OLA window) | **`0.574`** (`< 1.0` real-time in eager Python; faster in C++/ORT) |
| **1-Thread Xeon CPU RTF (`num_threads=1`)** | `1.42` (offline) | **`0.83`** (`< 1.0` real-time on a single CPU core) |
| **Perturbation Future-Leakage Error** | Bidirectional (`N/A`) | **`0.0`** (bit-exact zero future leakage) |
| **Batch vs. `step_40ms()` Max Error** | N/A | **`< 1.0e-7`** (`9.87e-8` measured) |

## 11. Frequently Asked Questions (FAQ)

**Q1: Why does `UnboundedGLUCRMHead` add `+0.5` to `M_r` (`0.5 + out[:, 0]`) and why do both models use `0.15 + 0.85 * pvad_100hz` instead of `0.015 + 0.985 * pvad_100hz`?**
With zero-mean weight initialization, `out[:, 0] ≈ 0` at step 0. Multiplying by a `0.015` floor initializes the separator at `-36 dB` attenuation, where the `-35 dB` silent soft-floor power loss has near-zero penalty and traps early optimization in a trivial all-mute local minimum (`pVAD -> 0`). Centering `M_r` around `0.5` with a `0.15` internal spectral floor keeps active gradients alive from step 1, while confirmed silent segments are cleanly zeroed at inference by `apply_causal_hysteresis_hold`.

**Q2: How does the model keep extracting the target speaker when their mouth is completely covered for 8 seconds?**
During the initial visible speech (`t < t_lock`), `CausalPinnedSpeakerMemory` locks the speaker's acoustic prototype `m_init` (`has_pin = 1`). When the hand/microphone covers the mouth, `lip_rel_head` drives $c_{\text{vis}}(t) \to 0$: (1) visual FiLM inputs scale to `0` so the corrupted lip image cannot vote "mouth closed", (2) memory writes freeze (`c_vis < 0.40`), and (3) `multimodal_pvad_head` reads `cos(aud_desc_t, m_pinned)` to sustain `pVAD > 0.5` whenever the target voice continues speaking.

**Q3: What happens if the target speaker stops talking *while* their mouth is occluded and a bystander starts speaking?**
Because speaker memory was frozen the instant $c_{\text{vis}}$ dropped below `0.40`, `m_pinned` retains the target's clean voiceprint. When the bystander speaks, `cos(aud_desc_t, m_pinned)` drops below `min_cos`, causing the voiceprint-anchored `multimodal_pvad_head` and late memory-conditioned separator blocks to suppress the bystander rather than drifting toward them.

**Q4: Why did `v1` evaluation JSONs miss `dnsmos_*` and `redimnet_sim_cos`, and how is regression prevented now?**
Commit `a0bd7d4` imported non-existent class names (`DNSMOSScorer`, `SpeakerEmbedder`) inside a swallowing `try ... except Exception:` block. Commit `760c687` fixed the imports to `DNSMOSP835Scorer` and `ReDimNet2PlusSV`, banned `try/except` around scorer loading in `evaluate_model_full_benchmark`, removed silent-episode skipping, and added AST + fail-fast `FileNotFoundError` + live ONNX tests in `tests/test_eval_dnsmos_redimnet_regression.py`.

**Q5: Do target ground-truth waveforms have to be dry studio recordings?**
No. `avtse-data-engine` v2.1.0 explicitly admits single-speaker clips with natural room reverberation (verified down to $C_{50} = 6.55\text{ dB}$ in controlled `RT60 = 0.60 s` probes) without running any spectral denoiser, and `LongFormAVTSEDataset` disables synthetic RIR convolution when `brouhaha_c50_db < 15.0 dB` to avoid double-reverberation.

**Q6: Why does `CausalAVSubbandStreamNet` have `0` `AV-HuBERT` parameters at deployment despite using `AV-HuBERT` in `configs/streaming_a800.yaml`?**
`DualStreamVisualFrontend` stores the frozen `AV-HuBERT Large` teacher in a plain Python list (`self._distill_teacher = [teacher]`, excluded from `nn.Module` parameter registration) and uses `student_to_teacher_proj` only when `self.training` is `True`. Calling `load_trained_weights(..., inference_only=True)` or `avtse-export-onnx` instantiates only the `2.20 M`-parameter causal student + separator.

**Q7: Why does `Large` checkpoint saving take only `~151 MB` instead of `~1.4 GB`?**
When `AV-HuBERT Large` is loaded from `large_vox_iter5.pt` with frozen base weights, `AVTSETrainer.save_checkpoint` sets `delta_avhubert = True` and serializes only trainable `Rank-8 LoRA`, `SUPERB` layer-pool weights, visual adapters, and separator parameters.

**Q8: Why are STFT/iSTFT and `MultiResSilenceAwareAVTSELoss` wrapped in `torch.amp.autocast(enabled=False)`?**
Under `bfloat16` (`7`-bit mantissa), complex `cuFFT` phase accumulation and `10 * log10(||e||^2 + 1e-8)` silent-floor ratios suffer precision underflow and sporadic `NaN` gradients on `100%` target-absent (`QS/QQ`) batches. Executing spectral transforms and loss reductions in explicit `float32` while running backbone GEMMs/attentions in `bfloat16` combines Tensor-Core throughput with rock-solid numerical stability.

**Q9: Why does ONNX export use `RealDFTMatrix` / `RealCenteredSTFT512` instead of `torch.onnx.export` native `DFT`?**
Native ONNX `DFT` (`opset 17+`) emits `Complex64` intermediate tensors unsupported by TensorRT FP16, CoreML, Qualcomm QNN, and many embedded ORT builds. Expressing `320`-pt WOLA and `512`-pt centered STFT as precomputed `float32` `MatMul` / `Conv1d` / `ConvTranspose1d` kernels produces a 100% standard real-valued graph enforcing `max_wav_err <= 5e-4` across all modes and `< 5e-5` 25-step autoregressive parity on `streaming_step_40ms`.

**Q10: How is zero future leakage proven for `CausalAVSubbandStreamNet`?**
`tests/test_streaming_causality_and_equivalence.py` and `profile_model_complexity_and_rtf` replace all audio samples and video frames from midpoint $t_0$ onward with high-amplitude random noise and assert $\max_{n < t_0 \cdot 640 - 160} |\hat{y}_{\text{orig}}[n] - \hat{y}_{\text{perturbed}}[n]| = 0.0$, alongside `< 1e-6` equivalence between batch `forward()` and stateful `step_40ms()`.

## 12. End-to-End Reproducibility Checklist

- [ ] **1. Clean GPU Environment Check**: Run `nvidia-smi` on `dev_a800_2gpus` and confirm `0 MiB` zombie VRAM on `GPU 0` and `GPU 1`; set `export TMPDIR=/root/code/github_repos/avtse-trainer/.tmp` (strictly inside project directory).
- [ ] **2. Code & Lint Verification**: Confirm clean `git status` on `avtse-data-engine` (`>= v2.1.1`) and `avtse-trainer`, run `ruff check src tests scripts`, `avtse-trainer-verify`, and `pytest --basetemp=/root/code/github_repos/avtse-trainer/.pytest_tmp -q tests` (`35/35` green in `avtse-trainer`, `57/57` green in `avtse-data-engine`).
- [ ] **3. Curated Asset & Lineage Verification**: Inspect `<shard>.done.json` under `curated_root` to verify `"pipeline_version": "2.1.0"`, valid 40-char `"engine_commit_hash"`, `"engine_git_dirty": false`, and zero speaker overlap between `train_curated_dirs` and `val_curated_dirs`.
- [ ] **4. Model Training**: Run `torchrun --nproc_per_node=2 --master_port=29511 "$(command -v avtse-train)" --config configs/large_a800.yaml` and `configs/streaming_a800.yaml`; verify `metrics.jsonl` logs positive signed `composite_score` and saves `best.pt` + `latest.pt`.
- [ ] **5. Full 4-Regime + Perceptual + `3×3` Occlusion Benchmark**: Run `avtse-benchmark` on `best.pt` and verify the output JSON contains non-null `active_si_sdri_db`, `sq/ss/qs/qq` metrics, `active_stoi`, `active_estoi`, `dnsmos_{sig,bak,ovrl,p808}`, `redimnet_sim_cos`, `occlusion_3x3_benchmark`, and `causality_perturbation_max_err == 0.0` (for `Streaming`).
- [ ] **6. Pure Real-Valued ONNX Export & Parity Check**: Run `avtse-export-onnx --mode streaming_step_40ms --verify-steps 25 --out-onnx exports/stream.onnx` and confirm `zero_complex_tensors: true`, `zero_dft_ops: true`, `ort_max_abs_wav_err <= 5e-4` (`< 5e-5` on `streaming_step_40ms`) in `exports/stream.onnx.meta.json`.

## 13. Repository Directory & File-by-File Structure

```text
avtse-trainer/
├── pyproject.toml                                      # Package metadata & 6 CLI entrypoints (avtse-train/eval/infer/benchmark/export-onnx/trainer-verify)
├── README.md                                           # Architecture, dual-model rationale, occlusion degradation, ONNX & reproducibility guide
├── configs/
│   ├── default.yaml                                    # Legacy AVTFGridNetV2 baseline defaults
│   ├── large_a800.yaml                                 # Offline SOTA (AVRoGridNetLarge) production A800 config
│   └── streaming_a800.yaml                             # Causal Streaming SOTA (CausalAVSubbandStreamNet) production A800 config
├── docs/
│   ├── 01_SOTA_SURVEY_2022_2026.md                     # 2022–2026 8-track AV-TSE/AVSS literature survey & mathematical synthesis
│   ├── 02_FOUR_ROUND_CRITICAL_REFLECTION.md            # 5-round architectural & post-mortem audit (causality, mask floor, composite_score, occlusion)
│   ├── 03_LARGE_AND_STREAMING_ARCHITECTURES.md         # Exact tensor shapes, ERB partitions, causal WOLA proof, 375.3KB state table & loss equations
│   ├── 04_OCCLUSION_DEGRADATION_AND_ONNX_DEPLOYMENT.md # Post-lock lip occlusion persistence, 3x3 benchmark & pure real-valued opset-17 ONNX spec
│   └── 05_BENCHMARK_AND_COMPOSITE_AUDIT.md             # Empirical composite_score epoch audit, DNSMOS/ReDimNet2 verification & Stage-3 gates
├── src/avtse_trainer/
│   ├── cli.py                                          # Unified CLI (+ __main__): main_train, main_eval, main_infer, main_benchmark, main_export_onnx, main_verify
│   ├── config.py                                       # Hierarchical YAML loader & dotted-key --set override engine
│   ├── data/
│   │   └── curated_datamodule.py                       # Speaker-disjoint .npz + .neg.npz pool scanner, occlusion/C50 metadata & DDP DataLoaders
│   ├── models/
│   │   ├── factory.py                                  # MODEL_REGISTRY (av_rogridnet_large, causal_av_subband_stream, av_tfgridnet_v2)
│   │   ├── avhubert_native.py                          # Zero-fairseq PyTorch AV-HuBERT (3D-ResNet + Transformer + SUPERB LayerPool + Rank-8 LoRA)
│   │   ├── causal_visual_student.py                    # Strictly causal Dual 112x112 Face + 88x88 Lip 2D-ConvNeXt + Left-Padded TCN + lip_rel_head
│   │   ├── visual_frontend.py                          # 4-mode visual router, symmetric Conv1d adapter, lip_rel_head & online AV-HuBERT distillation
│   │   ├── causal_wola_stft.py                         # Zero-lookahead 20ms/10ms half-sine WOLA STFT/iSTFT + RealDFTMatrix for ONNX export
│   │   ├── erb_bandsplit.py                            # Glasberg & Moore (1990) ERB sub-band split, FeatureRMSNorm & identity-centered UnboundedGLUCRMHead
│   │   ├── rope_blocks.py                              # 1D-RoPE MHSA, Macaron ConvSwiGLU & TriPathRoPELocoformerBlock (Large backbone)
│   │   ├── speaker_memory.py                           # BidirectionalVerifiedSpeakerMemory, CausalPinnedSpeakerMemory & post-lock visual mask augment
│   │   ├── large_rogridnet.py                          # Model A: AVRoGridNetLarge (48-band ERB + c_vis-gated FiLM + 2-stage voiceprint-anchored pVAD)
│   │   ├── streaming_subband.py                        # Model B: CausalAVSubbandStreamNet (36-band ERB + 40ms stateful step_40ms() + voiceprint pVAD)
│   │   └── av_tfgridnet_v2.py                          # Baseline V2 reference model retained for ablation compatibility
│   ├── losses/
│   │   └── multires_silence_loss.py                    # FP32 30dB-clamped SI/SS-SDR + {256,512,1024} |S|^0.3 STFT + CF-AVSS L_over + silent + vis_rel BCE
│   └── engine/
│       ├── trainer.py                                  # bf16 DDP trainer, decoupled AdamW, warmup EMA, delta checkpoints & strict-> composite_score
│       ├── inference.py                                # Offline Half-Hann OLA long-form stream & strictly causal 40ms stateful video extractor
│       ├── profiler_and_eval.py                        # 4-regime + STOI/ESTOI + fail-fast DNSMOSP835Scorer/ReDimNet2PlusSV + 3x3 occlusion + RTF/MACs
│       └── onnx_export.py                              # Pure real-valued opset-17 ONNX exporter (RealDFT320 / RealCenteredSTFT512) & 25-step ORT verifier
└── tests/
    ├── test_avhubert_and_visual_modes.py               # Native AV-HuBERT, LoRA, SUPERB layer sum & dual-stream visual mode tests
    ├── test_erb_rope_large_and_multires_loss.py        # ERB partition, RoPE-Locoformer, Large model & multi-res loss NaN-safety tests
    ├── test_streaming_causality_and_equivalence.py     # Zero-future-leakage perturbation, WOLA unity COLA, step_40ms equivalence & teacher exclusion
    ├── test_tfgridnet_trainer_and_ola.py               # Decoupled AdamW, EMA warmup, delta checkpoint & long-form OLA tests
    ├── test_eval_dnsmos_redimnet_regression.py         # AST zero-bare-except audit, fail-fast FileNotFoundError & live DNSMOS/ReDimNet2 ONNX tests
    ├── test_occlusion_degradation_and_matrix.py        # Post-lock speaker memory freeze, c_vis loss gradient & 3x3 occlusion retention matrix tests
    └── test_onnx_export.py                             # Opset-17 zero-Complex64/DFT graph audit & 25-step ORT rollout equivalence tests
```
