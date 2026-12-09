# avtse-trainer

**面向长视频静音抑制型音视频目标说话人提取（Long-Form Silence-Suppressing AV-TSE）的模型训练与流式推理框架（零 `fairseq` 原生 `AV-HuBERT` + `112×112` 全脸同源双流融合 + `pVAD` 锚定声纹记忆 `AV-TFGridNetV2`）**

- **Python**: `3.10+`
- **Runtime**: `PyTorch 2.4+ (CUDA 12.x, bfloat16 TensorCore)` · `DistributedDataParallel (torchrun)`
- **Companion Data Engine**: [`nanless/avtse-data-engine`](https://github.com/nanless/avtse-data-engine)
- **Author**: `nanless`
- **License**: `Apache-2.0`

`avtse-trainer` 是与跨数据集多模态提纯引擎 **[`avtse-data-engine`](https://github.com/nanless/avtse-data-engine)** 配套的生产级模型训练、评测与长视频流式推理仓库。本框架针对**长时连续视频音视频语音分离**任务实现了以下严格物理闭环：

1. **输入**：全长连续视频流（`25fps` 五点刚性对齐的 `112×112` 全脸 RGB）+ 全长连续带噪/多人混合音频流（`16kHz`，精确锁定 `1 帧视频 = 40.0 ms = 640 音频采样点 = 4 帧 STFT`）；
2. **有声段提取**：当目标说话人真实发声说话时，提取该目标说话人的**唯一纯净干声**（直达声 + 前 `50ms` 早期房间反射，彻底剥离背景噪声、BGM、晚期混响与其他说话人声音）；
3. **无声段抑制**：当目标说话人不说话时（包括闭嘴倾听、点头、微笑、咀嚼等非发声假唇动，或背景存在高能量旁人说话），**将输出音频彻底压制归零（输出精确全静音 `0.0`）**。

## 目录（Table of Contents）

1. [核心架构设计：如何同时吃满 `AV-HuBERT` 嘴唇音素特征与 `112×112` 全脸上下文？](#1-核心架构设计如何同时吃满-av-hubert-嘴唇音素特征与-112112-全脸上下文)
2. [四大核心建模创新](#2-四大核心建模创新)
3. [仓库目录结构](#3-仓库目录结构)
4. [环境安装与 `AV-HuBERT` 权重免 `fairseq` 绑定](#4-环境安装与-av-hubert-权重免-fairseq-绑定)
5. [单卡与双卡 A800 DDP 分布式混合精度训练指南](#5-单卡与双卡-a800-ddp-分布式混合精度训练指南)
6. [三种视觉运行模式一键切换（双流 SOTA / 跨模态蒸馏极速部署 / 纯嘴唇消融）](#6-三种视觉运行模式一键切换双流-sota--跨模态蒸馏极速部署--纯嘴唇消融)
7. [六维有声+静音正交评测与长视频 Overlap-Add 流式推理](#7-六维有声静音正交评测与长视频-overlap-add-流式推理)
8. [双 A800 服务器（`dev_a800_2gpus`）实测验证回执](#8-双-a800-服务器dev_a800_2gpus实测验证回执)
9. [深度技术文档索引](#9-深度技术文档索引)

## 1. 核心架构设计：如何同时吃满 `AV-HuBERT` 嘴唇音素特征与 `112×112` 全脸上下文？

```text
  LongFormAVTSEDataset (avtse-data-engine)
  ├── mixture_audio : (B, T_samples)           @ 16,000 Hz (Full-length noisy multi-talker mixture)
  └── target_video  : (B, T_frames, 3, 112, 112) @ 25.0 fps (5-pt canonical similarity-aligned RGB)
                             │
            ┌────────────────┴───────────────────┐  Zero-Overhead On-GPU Split (CANONICAL_112_KPS5)
            ▼                                    ▼
  [Lip Stream: y=57..112, x=28..84]    [Full-Face Stream: 112x112 RGB]
  ITU-R BT.601 Gray -> 88x88           LightweightFullFaceKinematicsEncoder (~1.8M params)
  Norm: (x - 0.421) / 0.165            (Jaw-cheek coupling + head-nod listening + occlusion)
            │                                    │
            ▼                                    ▼
  NativeAVHuBERTVisualEncoder          SymmetricVisualAdapter (Conv1d + DWConv1d)
  (Zero-Fairseq PyTorch 2.10 loader              │
   for large_vox_iter5.pt + Rank-8 LoRA)         │
            │                                    │
            └──────────► Occlusion-Aware Confidence Gate α_t ∈ [0, 1] ◄── vis_prior(t)
                                      │
                                      ▼  Fused 25Hz Visual Representation (40ms)
                         ┌────────────┴────────────┐
                         │   4x Linear Upsample    │  ──► 100Hz STFT Frame Rate (10ms hop)
                         ▼                         ▼
  [Complex STFT: n_fft=512, hop=160] ──► Early AV-TFGridNetV2 Blocks (Intra-Freq + Inter-Time + FiLM)
                                                   │
                                                   ├──► Parallel 25Hz Multimodal pVAD Silence Head
                                                   │       (BCE Loss + Schmitt Hysteresis Gate)
                                                   ▼
                                         AnchoredSpeakerMemoryBank
                                         (Updates prototype m_t ONLY when σ(pVAD) ≥ 0.65;
                                          FREEZES m_t during silent QS/QQ & occluded spans!)
                                                   │
                                                   ▼
                                         Late AV-TFGridNetV2 Blocks ──► Complex Ratio Mask + float32 iSTFT
```

## 2. 四大核心建模创新

1. **零 `fairseq` 依赖的纯 PyTorch 2.10 原生 `AV-HuBERT` 加载器 + `LoRA` 微调（`avhubert_native.py`）**：
   彻底摆脱老旧 `fairseq` / `omegaconf` 在 Python 3.10+ / PyTorch 2.10 下的编译冲突，直接读取官方 `large_vox_iter5.pt`（24 层 `1024` 维）或 `base_vox_iter5.pt`（12 层 `768` 维）及微调权重的全部 `3D-ResNet18 (PReLU)` 与 `dim=2` 权重归一化位置卷积参数（`missing_keys = 0`），精确对齐 `[zeros_audio, feat_video]` 模态拼接顺序，并支持仅用不到 `0.8M` 可训练参数的 `Rank-8 LoRA` 适配目标人分离任务。
2. **同源一图双流与遮挡感知动态门控（`DualStreamVisualFrontend`）**：
   利用 `avtse-data-engine` 五点刚性对齐锁定的固定嘴部锚点 `(56, 85)`，在 GPU `forward()` 内零关键点检测开销同时生成 `AV-HuBERT` 原生尺度的 `88×88` 灰度嘴唇流（保住音素/齿音分离上限）与 `112×112` 全脸运动学流（识破无下颌联动的微笑/咀嚼假唇动、倾听点头反例以及手/麦克风挡嘴状态）。
3. **`pVAD` 锚定声纹记忆冻结库（`AnchoredSpeakerMemoryBank`）**：
   仅在多模态 `pVAD` 置信度 $\ge 0.65$ 的高可靠目标发声帧更新目标说话人声学原型 $m_t$，在 `QS / QQ` 目标闭嘴期与遮挡期**严格冻结记忆更新**，彻底根治长对话静默期间干扰说话人污染目标声纹记忆槽的顽疾。
4. **支持跨模态特征蒸馏的无 `AV-HuBERT` 极速部署模式（`distilled_fullface_student`）**：
   参照 ICLR 2026 `Dolphin` 蒸馏思路，支持在训练期以冻结 `AV-HuBERT` 为 Teacher 将唇部音素同步特征蒸馏进 `1.8M` 参数的全脸轻量编码器，推理期彻底卸载 `AV-HuBERT` 即可实现低延迟实时提取。

## 3. 仓库目录结构

```text
avtse-trainer/
├── configs/
│   ├── default.yaml                         # 模型结构、三种视觉模式、差分学习率与流式推理默认配置
│   └── dev_a800_2gpus.yaml                  # 双卡 A800 生产训练配置（绑定本地 large_vox_iter5.pt 与提纯语料）
├── docs/
│   ├── 01_DUAL_FACE_LIP_AND_ZERO_FAIRSEQ_AVHUBERT.md  # 同源全脸-嘴唇双流与免 fairseq 加载 AV-HuBERT 详解
│   ├── 02_AV_TFGRIDNET_V2_AND_SPEAKER_MEMORY.md       # 4:1 时钟对齐 TF-GridNetV2 与声纹记忆冻结机制
│   └── 03_DDP_TRAINING_DISTILLATION_AND_OLA_INFERENCE.md # DDP 混合精度训练、跨模态蒸馏与长视频推理规范
├── env/
│   └── setup_trainer_env.sh                 # 复用/引导 avtse-data-engine GPU Conda 环境并注册 CLI
├── scripts/
│   ├── train.py                             # 单卡 / torchrun 多卡 DDP bfloat16 训练入口
│   ├── evaluate.py                          # 六维有声分离 + 静音抑制评测脚本
│   ├── infer_long_video.py                  # 原始长视频端到端目标人提取与迟滞静音钳位推理脚本
│   └── verify_trainer_e2e.py                # 真实 AV-HuBERT 加载 + 前向反向 + 20s 滑窗 OLA 闭环验证
├── src/avtse_trainer/
│   ├── config.py                            # 分层 YAML + --set 点号命令行覆盖解析器
│   ├── cli.py                               # avtse-train / avtse-eval / avtse-infer / avtse-trainer-verify
│   ├── models/
│   │   ├── avhubert_native.py               # 纯 PyTorch 2.10 免 fairseq 官方 AV-HuBERT 加载器 + LoRA
│   │   ├── visual_frontend.py               # 三模式全脸+嘴唇双流门控前端与 Teacher-Student 蒸馏
│   │   └── tfgridnet_avtse.py               # AV-TFGridNetV2 + 并行 25Hz pVAD 头 + 锚定声纹记忆库
│   ├── data/
│   │   └── curated_datamodule.py            # 对接 avtse-data-engine Parquet/NPZ 资产的说话人隔离加载器
│   └── engine/
│       ├── trainer.py                       # DDP + bfloat16 + 差分学习率 + EMA + 检查点管理
│       └── inference.py                     # 零局部归一化 Half-Hann Overlap-Add 长视频流式推理引擎
└── tests/
    ├── test_avhubert_and_dual_visual.py     # 原生 AV-HuBERT 权重回环、LoRA 零偏置等价性与三模式测试
    └── test_tfgridnet_trainer_and_ola.py    # 静音声纹记忆冻结、训练闭环与多窗口 Overlap-Add 测试
```

## 4. 环境安装与 `AV-HuBERT` 权重免 `fairseq` 绑定

`avtse-trainer` 与 `avtse-data-engine` 共享同一个经过 CUDA 12.8 / PyTorch 2.10 / ONNXRuntime-GPU 验证的 Conda 环境（`/root/miniforge3/envs/avtse-data-engine`）：

```bash
cd /root/code/github_repos/avtse-trainer
bash env/setup_trainer_env.sh
conda activate avtse-data-engine
```

`configs/dev_a800_2gpus.yaml` 已默认绑定服务器现存的官方 Meta `AV-HuBERT Large` 预训练权重：
- `visual.avhubert_ckpt_path`: `/root/code/github_repos/MMS-LLaMA-fork/pretrained_models/avhubert/large_vox_iter5.pt`
- 也可一键切换为抗噪微调版权重：`/root/code/github_repos/whisper-flamingo-fork/models/large_noise_pt_noise_ft_433h_only_weights.pt`

运行一键端到端 GPU 闭环核验（实测免 `fairseq` 加载 24 层 `AV-HuBERT Large` + `bfloat16` 训练反向传播 + `20s` 多窗口 Overlap-Add 流式推理）：

```bash
avtse-trainer-verify --config configs/dev_a800_2gpus.yaml
```

## 5. 单卡与双卡 A800 DDP 分布式混合精度训练指南

### 5.1 双卡 A800 分布式训练（推荐生产方式）

```bash
torchrun --nproc_per_node=2 scripts/train.py \
  --config configs/dev_a800_2gpus.yaml \
  --set data.curated_dirs='["/root/group-shared/voiceprint/data/multimodal/multimodal/audio-visual/derived/avtse_curated_v1/avspeech"]'
```

### 5.2 单卡调试或快速迭代

```bash
avtse-train --config configs/dev_a800_2gpus.yaml --max-steps-per-epoch 100
```

训练过程中会在 `experiment.output_dir` 下自动维护：
- `metrics.jsonl`：每轮训练损失与 6 项验证集有声/静音指标流水；
- `latest.pt` / `best.pt`：包含模型权重、`EMA` 影子权重、优化器状态与完整配置字典（`best.pt` 基于有声 `SI-SDRi` + 静音抑制比 `ESR_dB` - 误提取率 `FER` 联合打分自动选优）。

## 6. 三种视觉运行模式一键切换（双流 SOTA / 跨模态蒸馏极速部署 / 纯嘴唇消融）

```bash
# 模式 1（默认 SOTA）：88x88 AV-HuBERT (冻结+LoRA) + 112x112 轻量全脸 + 遮挡置信度门控
torchrun --nproc_per_node=2 scripts/train.py --config configs/dev_a800_2gpus.yaml --set visual.mode=dual_avhubert_face

# 模式 2（轻量极速部署）：训练期用冻结 AV-HuBERT 蒸馏 112x112 全脸 Student，推理期 0 AV-HuBERT 开销
torchrun --nproc_per_node=2 scripts/train.py --config configs/dev_a800_2gpus.yaml --set visual.mode=distilled_fullface_student

# 模式 3（纯嘴唇基线）：仅使用从 112x112 原位切出的 88x88 AV-HuBERT 嘴唇流
torchrun --nproc_per_node=2 scripts/train.py --config configs/dev_a800_2gpus.yaml --set visual.mode=lip_only_avhubert
```

## 7. 六维有声+静音正交评测与长视频 Overlap-Add 流式推理

### 7.1 验证集六维正交评测

```bash
avtse-eval \
  --config configs/dev_a800_2gpus.yaml \
  --checkpoint /root/group-shared/voiceprint/exp/avtse_trainer/av_tfgridnet_v2_avhubert_large/best.pt
```

同时汇报有声段分离质量（`active_si_sdri_db`、`active_sdr_db`）与静音反例段抑制质量（`silent_output_power_dbfs`、`silent_esr_db`、`quiet_csr`、`fer`）。

### 7.2 任意时长原始视频端到端目标人语音提取（自动追踪人脸 + 滑窗 Overlap-Add + 迟滞归零）

```bash
avtse-infer \
  --config configs/dev_a800_2gpus.yaml \
  --checkpoint /root/group-shared/voiceprint/exp/avtse_trainer/av_tfgridnet_v2_avhubert_large/best.pt \
  --video /path/to/meeting_or_interview.mp4 \
  --face-x 0.35 --face-y 0.42 \
  --out-wav outputs/target_speaker_clean.wav
```

## 8. 双 A800 服务器（`dev_a800_2gpus`）实测验证回执

- **单元测试与代码规范**：`pytest -v` 全部通过，`ruff check src tests scripts` **0 告警**；
- **免 `fairseq` 加载官方 `large_vox_iter5.pt` 实测**：在 `Python 3.10.20 + PyTorch 2.10.0+cu128` 环境下直接加载 24 层 `1024` 维官方 `AV-HuBERT Large` 视觉主干（`missing_keys = 0`），注入 `Rank-8 LoRA` 后在 A800 `bfloat16` 下完成双流前向、`SilenceAwareAVTSELoss` 反向传播、`EMA` 更新以及 `20.0s` 跨窗口锚定记忆 Overlap-Add 流式推理。

## 9. 深度技术文档索引

- [`docs/01_DUAL_FACE_LIP_AND_ZERO_FAIRSEQ_AVHUBERT.md`](docs/01_DUAL_FACE_LIP_AND_ZERO_FAIRSEQ_AVHUBERT.md)：同源全脸-嘴唇双流架构与免 `fairseq` 原生 `AV-HuBERT` 加载机制
- [`docs/02_AV_TFGRIDNET_V2_AND_SPEAKER_MEMORY.md`](docs/02_AV_TFGRIDNET_V2_AND_SPEAKER_MEMORY.md)：`AV-TFGridNetV2` 时频分离主干与 `pVAD` 锚定声纹记忆冻结机制
- [`docs/03_DDP_TRAINING_DISTILLATION_AND_OLA_INFERENCE.md`](docs/03_DDP_TRAINING_DISTILLATION_AND_OLA_INFERENCE.md)：双卡 A800 DDP 训练、跨模态蒸馏与长视频 Overlap-Add 流式推理规范

## Author & License

- **Author**: `nanless`
- **License**: [Apache License 2.0](LICENSE)
