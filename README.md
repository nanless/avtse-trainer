# `avtse-trainer`（v2.1 技术白皮书与主工程手册）

**面向长视频静音抑制与目标锁定后抗遮挡的音视频目标说话人提取（Long-Form Audio-Visual Target Speaker Extraction, AV-TSE）双版本 PyTorch 2.x 训练、优雅降级、四态与 `3×3` 遮挡矩阵全量基准评测及纯实数（`opset 17`，零 `Complex64` 张量、零 `DFT/STFT` 算子、零 `Unfold` 算子）ONNX 生产部署框架**

- **运行环境**：`Python >= 3.10` · `PyTorch >= 2.1`（`CUDA 12.x`，`bfloat16` AMP + 显式 `float32` 频谱与损失守卫） · `ONNX opset 17`（`onnxruntime-gpu` / TensorRT / CoreML / 单核 CPU）
- **上游配对引擎**：`avtse-data-engine >= v2.1.0`（自然房间混响保留、正负资产物理隔离、三路径分层遮挡标注、`C50 < 15.0 dB` 防双重混响守卫）
- **回归测试基线**：`9` 个测试模块 · **`36` 项 `pytest` 单元测试与因果/流式/ONNX 等价性验证**
- **作者与许可协议**：`nanless` · `Apache-2.0`

## 章节导航目录

1. [项目愿景与四态静音抑制及锁定后长时唇部遮挡物理问题契约](#1-项目愿景与四态静音抑制及锁定后长时唇部遮挡物理问题契约)
2. [系统端到端架构全景图与双模型逐阶段张量流追踪](#2-系统端到端架构全景图与双模型逐阶段张量流追踪)
3. [双版本模型设计动机、核心数学原理与工程权衡矩阵](#3-双版本模型设计动机核心数学原理与工程权衡矩阵)
4. [目标锁定后唇部遮挡优雅降级架构（`full_occlusion / half_occlusion / turn_away`）](#4-目标锁定后唇部遮挡优雅降级架构full_occlusion--half_occlusion--turn_away)
5. [环境安装、`dev_a800_2gpus` 预训练模型绑定表与 `avtse-data-engine v2.1` 数据池对接规范](#5-环境安装dev_a800_2gpus-预训练模型绑定表与-avtse-data-engine-v21-数据池对接规范)
6. [全量 YAML 配置参数逐项字典（覆盖全部 4 套配置文件）](#6-全量-yaml-配置参数逐项字典覆盖全部-4-套配置文件)
7. [6 大 CLI 命令行工具与双卡流水线脚本完整参考手册](#7-6-大-cli-命令行工具与双卡流水线脚本完整参考手册)
8. [训练机制、有符号 `composite_score` 选模公式及 `-30.0 dB` 全零静音防虚高 `SI-SDR` 守卫](#8-训练机制有符号-composite_score-选模公式及--300-db-全零静音防虚高-si-sdr-守卫)
9. [全量评测体系：四态声学指标、零异常吞没 `DNSMOS/ReDimNet2` 及 `3×3` 锁定后遮挡保持率矩阵](#9-全量评测体系四态声学指标零异常吞没-dnsmosredimnet2-及-33-锁定后遮挡保持率矩阵)
10. [纯实数 `opset 17` ONNX 导出与 Python `onnxruntime` 实时 `40 ms` 循环接入指南](#10-纯实数-opset-17-onnx-导出与-python-onnxruntime-实时-40-ms-循环接入指南)
11. [算法延迟严格数学证明与 `dev_a800_2gpus` 实测硬件算力 / RTF / 因果扰动基准表](#11-算法延迟严格数学证明与-dev_a800_2gpus-实测硬件算力--rtf--因果扰动基准表)
12. [12 个深度技术问答（FAQ）与端到端可复现性核查清单](#12-12-个深度技术问答faq与端到端可复现性核查清单)
13. [仓库完整目录树、9 个测试文件（36 项单测）回归矩阵与专题白皮书导读索引](#13-仓库完整目录树9-个测试文件36-项单测回归矩阵与专题白皮书导读索引)

## 1. 项目愿景与四态静音抑制及锁定后长时唇部遮挡物理问题契约

传统学术界 AV-TSE 基准（如 `LRS2-2Mix`、`VoxCeleb2-2Mix`）通常仅在 `2–5 s` 的极短干声片段上评测：目标说话人全程 100% 持续发声、正脸嘴唇无任何遮挡、且录音环境接近消声室干声。将在此类假设下训练的模型直接部署至真实多人会议、远程视频通话、智能眼镜拾音或现场访谈时，会触发三类灾难性工程失效：

1. **目标静默期的旁人漏音崩溃（`QS` 态失效）**：当镜头锁定的目标说话人处于静默倾听、刚性点头、微笑或咀嚼等非发声唇动状态，而画外或同框旁人大声说话时，仅由尺度不变信噪比（`SI-SDR`）驱动的传统模型会将旁人语音大幅泄漏至输出端（误提取率 `FER > 60%`）。
2. **目标锁定后的唇部遮挡误静音与声纹毒化崩溃**：在模型已通过前段清晰音唇同步锁定目标说话人声纹后，真实用户极易发生抬手托腮、手持麦克风/水杯遮挡嘴部（`full_occlusion` / `half_occlusion`）或转身面向白板书写（`turn_away`）。纯视觉主导模型会将静态遮挡纹理误判为“闭嘴静默”从而瞬间切断目标人正在持续输出的语音；而若盲目放宽声纹记忆更新门限，遮挡期一旦旁人插话又会导致声纹记忆槽被迅速毒化串人。
3. **消声室干声过拟合与自然混响失配**：真实房间录音天然携带早期与晚期混响反射（清晰度指数 $C_{50} \in [6, 20]\text{ dB}$，混响时间 $RT_{60} \in [0.15, 0.70]\text{ s}$）。强行用谱掩码降噪器将训练真值“干声化”会造成严重的相位涂抹失真。

`avtse-trainer` 围绕统一的**四态对话静音抑制 + 锁定后长时遮挡持续提取 + 自然混响真值兼容**物理契约，一次性根治上述三类失效：

| 工况代号 / 契约维度 | 目标说话人声学状态 | 干扰人 / 背景噪声状态 | 在线混音采样占比 | 物理提取与抑制契约目标 |
| :-- | :-- | :-- | --: | :-- |
| **`SQ`（目标独讲态）** | 活跃发声（含自然早期/晚期混响） | 无干扰说话人，仅含环境底噪 | `23%` | 无损保留目标人音色、清辅音瞬态与自然房间混响，剥离稳态与非稳态底噪 |
| **`SS`（多人重叠态）** | 活跃发声（含自然早期/晚期混响） | `1–3` 名干扰说话人重叠发声 + 底噪 | `42%` | 依据音唇同步与锁定声纹剥离同/异性别竞争说话人，杜绝反相干涉削顶音乐噪声 |
| **`QS`（目标静默抗漏态）** | 画面可见但静默（含点头/微笑/非发声唇动硬负例） | 强干扰说话人大声发声 + 底噪 | `23%` | 训练期将残余功率压制在混合功率 `-35 dB` 软地板以下，推理期经因果施密特迟滞门置零 |
| **`QQ`（纯底噪静默态）** | 静默 | 无干扰说话人，仅环境底噪 | `12%` | 零直流偏置嘶嘶声注入（残差支路 `0.0` 门控下限），输出彻底静默 |
| **锁定后长时遮挡持久化** | 前段可见发声锁定后，持续发声但唇部受遮挡 | 单讲或多人重叠干扰持续存在 | `65%` 触发率（含 `>5 s` 长时遮挡） | $c_{\text{vis}}(t) \to 0$ 时关闭视觉假闭嘴 FiLM 注入，`c_vis < 0.40` 100% 硬冻结声纹记忆，由 6 维先读后写声纹锚定 `pVAD` 维持连续提取 |
| **自然混响真值兼容** | 保留原始单人自然混响（`used_phase_mask_purifier = False`） | 共享房间声学条件 | 全量样本 | 当源片段 `brouhaha_c50_db < 15.0 dB` 时自动跳过合成 RIR 卷积，彻底杜绝非物理双重混响 |

## 2. 系统端到端架构全景图与双模型逐阶段张量流追踪

### 2.1 全链路多模态训练、遮挡优雅降级与纯实数 ONNX 部署流程图

```mermaid
flowchart TD
    DE["avtse-data-engine v2.1 精炼资产池 (.npz + .target.wav + .neg.npz + 三路径遮挡标注)"] --> DM["curated_datamodule 与 LongFormAVTSEDataset (SS 42% / SQ 23% / QS 23% / QQ 12% + C50 小于 15dB 防双混响守卫)"]
    DM --> VID["目标人脸视频序列 target_video (B, T_f, 3, 112, 112) @ 25fps"]
    DM --> MIX["单通道混合音频波形 mixture_audio (B, T_f * 640) @ 16kHz"]

    VID --> BRIDGE["GPU 原位全脸-唇部桥接 split_face_and_avhubert_lip: 112x112 RGB 全脸 + 88x88 灰度唇部 + 基础在场先验 vis_prior"]
    BRIDGE --> VFRONT["双模视觉前端: AV-HuBERT Large 24层 SUPERB+LoRA (离线版) 或 帧独立 2D-ConvNeXt + 左填充因果 TCN 学生网络 (流式版)"]
    VFRONT --> REL["因果唇部可靠度头 lip_rel_head: c_vis(t) = vis_prior(t) * sigmoid(z_rel(t))"]
    REL --> VMASK["训练期锁定后特征级诱饵掩码 apply_training_post_lock_visual_mask (50% 置零 / 50% 静态历史帧诱饵)"]
    VMASK --> VFEAT["可靠度门控视觉特征 v_gated(t) = c_vis(t) * v_raw(t) (当 c_vis 趋近 0 时平滑切断假闭嘴信号)"]

    MIX --> STFT["显式 FP32 频谱前端: 512点中心化 STFT (离线版 F=257) 或 320点半正弦因果 WOLA (流式版 F=161)"]
    STFT --> ERB["Glasberg-Moore 心理声学 ERB 子带拆分: 48子带 emb=96 (离线版) 或 36子带 emb=64 (流式版)"]
    ERB --> EARLY["前半段时频分离块 (3层 RoPE-Locoformer 或 2层 CausalSubbandGridBlock) + c_vis 门控视觉 FiLM"]
    VFEAT --> EARLY

    EARLY --> POOL["25Hz 音频说话人描述符池化 aud_25hz_pool (离线 128维 / 流式 96维)"]
    POOL --> MEMREAD["先读后写亲和度查询 compute_affinity / query_step_affinity: 计算 cos(e_t, m_pinned) 与锁定标志 has_pin"]
    MEMREAD --> PVAD["6路互补输入声纹锚定 multimodal_pvad_head: 融合音频 + 门控视觉 + 视觉pVAD + c_vis + mem_cos + has_pin"]
    VFEAT --> PVAD
    PVAD --> MEMWRITE["三重门控抗漂移声纹记忆写入 (pVAD 大于等于 0.65 且 c_vis 大于等于 0.40 且余弦校验通过; 遮挡期 100% 硬冻结)"]
    MEMWRITE --> MEMREAD

    MEMWRITE --> LATE["记忆偏置注入 mem_to_grid + 后半段时频分离块 (3层 RoPE-Locoformer 或 2层 CausalSubbandGridBlock)"]
    LATE --> DEC["恒等中心化无界 GLU 复数比值掩码与残差头 UnboundedGLUCRMHead: (0.15 + 0.85*pVAD)*(0.5 + M_r + j*M_i)*X + pVAD*(R_r + j*R_i)"]
    DEC --> ISTFT["显式 FP32 iSTFT 或 因果 WOLA 重叠相加合成 (10.0ms WOLA 延迟 / 50.0ms 25fps 双模态锁步总延迟)"]
    ISTFT --> LOSS["训练侧: FP32 MultiResSilenceAwareAVTSELoss (30dB 混合SDR + 三分辨率压缩STFT + CF-AVSS防过抑制 + 静音软地板 + 双BCE + 在线蒸馏)"]
    ISTFT --> DEPLOY["推理与部署侧: 因果施密特迟滞门 apply_causal_hysteresis_hold + 纯实数 Opset-17 ONNX 图 (零 Complex64 / 零 DFT / 零 Unfold)"]
```

### 2.2 双模型信号与张量流盒式拓扑对比图

```text
输入多模态样本: mixture_audio (B, T_f * 640) @ 16kHz   |   target_video (B, T_f, 3, 112, 112) @ 25fps
                                                      |
       ┌──────────────────────────────────────────────┴──────────────────────────────────────────────┐
       ▼ [模型 A: AVRoGridNetLarge (离线极限 SOTA 版)]     ▼ [模型 B: CausalAVSubbandStreamNet (流式因果 SOTA 版)]
 • 视觉前端 (dual_avhubert_face):                      • 视觉前端 (causal_dual_student):
   88x88 免fairseq AV-HuBERT Large (24层 SUPERB 聚合     帧独立 2D-ConvNeXt 全脸(112,3ch) + 唇部(88,1ch) 空间茎
   + 全24层 q/v Rank-8 LoRA) + 112x112 全脸运动编码器    + 2层严格左填充扩张 TCN (k=3, d=1,2, pad_left=2,4)
   + 对称卷积适配器 + alpha_gate + lip_rel_head          + alpha_gate + lip_rel_head -> (B, T_f, 192)
   -> v_gated: (B, T_f, 384), c_vis: (B, T_f)            [训练期冻结 AV-HuBERT 在线蒸馏; 部署态 0 Teacher 参数]
 • 频谱分析 (FP32, center=True):                       • 因果 WOLA 分析 (FP32, center=False, 左缓冲 160 点):
   512点 FFT, win=400, hop=160 -> (B, 2, 4*T_f+1, 257)   320点半正弦窗 W=320, H=160 -> (B, 2, 4*T_f, 161)
 • 心理声学 ERB 子带拆分 (48 子带, 15个 1-bin 低频带): • 心理声学 ERB 子带拆分 (36 子带, 14个 1-bin 低频带):
   FeatureRMSNorm + 逐带线性投影 -> (B, 96, T_s, 48)     FeatureRMSNorm + 逐带线性投影 -> (B, 64, 4*T_f, 36)
 • 前半段分离主干 (3x TriPathRoPELocoformerBlock):     • 前半段分离主干 (2x CausalSubbandGridBlock):
   频带 BiGRU+RoPE-MHSA+ConvSwiGLU -> 时序 Macaron       频带帧内 BiGRU(零时延) -> 时序单向 UniGRU(hidden=128)
   ConvSwiGLU+RoPE-MHSA -> 线性插值 100Hz 视觉门控FiLM   -> 左填充(pad=2) ConvSwiGLU -> ZOH repeat(4) 视觉FiLM
 • 双向校验记忆与两阶段声纹锚定 pVAD (D_mem=128):      • 单步因果钉死记忆与先读后写声纹锚定 pVAD (D_mem=96):
   prelim_pvad(514->1) -> BidirectionalVerifiedMemory    query_step_affinity(读 0.5*m_init+0.5*m_ema)
   (open=0.65, vis>=0.40, cos>=0.35) -> 6路融合          -> 6路融合 multimodal_pvad(292->96->1) -> forward_step
   multimodal_pvad(516->128->1) -> mem_to_grid(128->96)  (open=0.65, vis>=0.40, cos_init>=0.30) -> mem_to_grid
 • 后半段分离主干 (3x TriPathRoPELocoformerBlock)      • 后半段分离主干 (2x CausalSubbandGridBlock)
   + UnboundedGLUCRMHead -> crm_ri, res_ri (F=257)       + UnboundedGLUCRMHead -> crm_ri, res_ri (F=161)
 • FP32 中心化 iSTFT + 长音频半汉宁滑动窗 OLA:         • FP32 因果 WOLA 合成 + 有状态 step_40ms() 帧循环:
   生产配置 12.0s 窗 / 6.0s 跳步 + 跨窗声纹记忆传递      640 采样入 -> 640 采样出 + 15 个 O(1) 状态张量 (375.3KB)
```

### 2.3 双模型端到端逐阶段精确张量维度流追踪表

设批次大小为 $B$，`25 fps` 视频总帧数为 $T_f$（对应 `16 kHz` 音频总采样点数 $N = 640 T_f$；在 `CausalAVSubbandStreamNet.step_40ms()` 单步流式模式下固定为 $B = 1, T_f = 1, N = 640$）。离线模型中心化 STFT 帧数为 $T_s = 4 T_f + 1$，流式模型零前瞻 WOLA 帧数为 $T_h = 4 T_f$。

| 处理阶段 | `AVRoGridNetLarge` 模块与精确输出张量形状 | `CausalAVSubbandStreamNet` 模块与精确输出张量形状 | 数值精度契约 |
| :-- | :-- | :-- | :-- |
| **1. 原始双模态输入** | `mixture_audio`: `(B, 640*T_f)`；`target_video`: `(B, T_f, 3, 112, 112)` | `mixture_audio`: `(B, 640*T_f)`（单步 `(1, 640)`）；`target_video`: `(B, T_f, 3, 112, 112)`（单步 `(1, 1, 3, 112, 112)`） | `float32` |
| **2. 全脸-唇部原位拆分** | `full_face_5d`: `(B, 3, T_f, 112, 112)`；`lip_88_5d`: `(B, 1, T_f, 88, 88)`；`vis_prior`: `(B, T_f)` | 同左（`CausalDualFaceLipStudent` 原位重排至帧独立空间维） | `float32` / `bf16` |
| **3. 视觉编码与可靠度门控** | `AV-HuBERT`(24层聚合 `(B, T_f, 1024)` -> `lip_adapter` `(B, T_f, 384)`) + `face_encoder` (`(B, T_f, 256)` -> `face_adapter` `(B, T_f, 384)`) -> `vis_25hz`: `(B, T_f, 384)`，`c_vis`: `(B, T_f)` | `face_stem`(128) + `lip_stem`(128) -> `alpha_gate` 融合(192) -> 2×`_CausalDilatedTCNBlock` -> `vis_25hz`: `(B, T_f, 192)`，`c_vis`: `(B, T_f)` | `bf16`（训练）/ `float32`（部署） |
| **4. 视觉 25Hz→100Hz 对齐** | `F.interpolate(mode="linear")` -> `vis_100hz`: `(B, 4*T_f+1, 384)` | 因果零阶保持 `repeat_interleave(4, dim=1)` -> `vis_100hz`: `(B, 4*T_f, 192)`（单步 `(1, 4, 192)`） | `bf16` / `float32` |
| **5. 频谱分析前端** | `torch.stft(512, 160, 400, center=True)` -> `x_in`: `(B, 2, 4*T_f+1, 257)` | `CausalWOLASTFT.analyze_batch_ri(320, 160)` -> `spec_ri`: `(B, 2, 4*T_f, 161)`（单步 `(1, 2, 4, 161)`） | **强制 `float32`**（退出 AMP） |
| **6. ERB 子带拆分投影** | `PsychoacousticERBBandSplit(512, 48, 96)` -> `grid`: `(B, 96, 4*T_f+1, 48)` | `PsychoacousticERBBandSplit(320, 36, 64)` -> `grid`: `(B, 64, 4*T_f, 36)`（单步 `(1, 64, 4, 36)`） | `bf16` / `float32` |
| **7. 前半段时频分离块** | `3 × TriPathRoPELocoformerBlock` -> `grid`: `(B, 96, 4*T_f+1, 48)` | `2 × CausalSubbandGridBlock` -> `grid`: `(B, 64, 4*T_f, 36)` + 每层状态 `(h_gru: (1, 36*B, 128), c_conv: (36*B, 256, 2))` | `bf16` / `float32` |
| **8. 25Hz 音频描述符池化** | 频带均值 + 线性下采样 + `Linear(96, 128)` -> `aud_desc_25hz`: `(B, T_f, 128)` | 频带均值 + 每 4 步分组均值 + `Linear(64, 96)` -> `aud_desc_25hz`: `(B, T_f, 96)` | `bf16` / `float32` |
| **9. 声纹锚定 pVAD 与记忆更新** | `prelim_pvad_head(514->1)` -> `compute_affinity` -> `multimodal_pvad_head(516->128->1)` -> `pvad_prob_25hz`: `(B, T_f)`；`speaker_memory` -> `mem_mod_25hz`: `(B, T_f, 128)` | 逐帧循环：`query_step_affinity` -> `multimodal_pvad_head(292->96->1)` -> `pvad_prob_25hz`: `(B, T_f)`；`forward_step` -> `mem_mod_25hz`: `(B, T_f, 96)` | `bf16` / `float32` |
| **10. 记忆注入与后半段分离** | `mem_bias_100hz`: `(B, 96, 4*T_f+1, 1)` 加性注入 -> `3 × TriPathRoPELocoformerBlock` -> `(B, 96, 4*T_f+1, 48)` | `mem_to_grid` + `repeat_interleave(4)`: `(B, 64, 4*T_f, 1)` 加性注入 -> `2 × CausalSubbandGridBlock` -> `(B, 64, 4*T_f, 36)` | `bf16` / `float32` |
| **11. 无界 GLU 复数掩码解码** | `UnboundedGLUCRMHead(512, 48, 96)` -> `crm_ri`: `(B, 2, 4*T_f+1, 257)`，`res_ri`: `(B, 2, 4*T_f+1, 257)` | `UnboundedGLUCRMHead(320, 36, 64)` -> `crm_ri`: `(B, 2, 4*T_f, 161)`，`res_ri`: `(B, 2, 4*T_f, 161)` | `bf16` / `float32` |
| **12. 频谱重构与时域合成** | 实虚部复数乘加 + `torch.istft(..., length=640*T_f)` -> `est_audio`: `(B, 640*T_f)` | 复数乘加 + `wola.synthesize_batch_ri` -> `est_audio`（对齐态）与 `est_audio_streaming`（延迟态）: `(B, 640*T_f)` | **强制 `float32`**（退出 AMP） |

## 3. 双版本模型设计动机、核心数学原理与工程权衡矩阵

### 3.1 `MODEL_REGISTRY` 三套注册架构说明（`src/avtse_trainer/models/factory.py`）

单套模型架构无法同时兼顾离线后期制作的极限分离容量与 `<100 ms` 实时通信的严苛算力约束。`MODEL_REGISTRY` 提供三套共享同一数据加载器、损失套件与评测引擎的模型：

1. **`"av_rogridnet_large"`（别名 `"large"`）→ `AVRoGridNetLarge`（`models/large_rogridnet.py`）**：离线极限性能旗舰版（`~333.97M` 总参数 / `~9.46M` 可训练参数，`37.19 GMACs/s`）。
2. **`"causal_av_subband_stream"`（别名 `"streaming"`、`"small"`）→ `CausalAVSubbandStreamNet`（`models/streaming_subband.py`）**：低延迟严格因果流式旗舰版（部署参数 `~2.20M`，`4.37 GMACs/s`，`50.0 ms` 双模态锁步延迟，`375,300 Bytes` 恒定状态内存）。
3. **`"av_tfgridnet_v2"` → `AVTFGridNetV2`（`models/tfgridnet_avtse.py`）**：保留用于消融对比的均匀 `stride=4` 频轴降采样与有界 `2.0 * tanh` 掩码参考基线。

### 3.2 双旗舰模型全维度工程权衡矩阵

| 技术维度 | `AVRoGridNetLarge`（离线旗舰版 `Large`） | `CausalAVSubbandStreamNet`（流式旗舰版 `Streaming`） | 核心工程权衡依据 |
| :-- | :-- | :-- | :-- |
| **生产配置文件** | `configs/large_a800.yaml` | `configs/streaming_a800.yaml` | 注册表显式解耦，共享同一套四态数据池与评测门禁 |
| **视觉骨干 (`visual.mode`)** | `"dual_avhubert_face"`：免 `fairseq` `AV-HuBERT Large`（24 层 SUPERB + `Rank-8 LoRA`）+ `112×112` 全脸编码器（`face_dim=256, fused_dim=384`） | `"causal_dual_student"`：帧独立双路 `112×112` 全脸 + `88×88` 唇部 2D-ConvNeXt + 左填充因果 TCN（`face_dim=128, fused_dim=192`） | `Large` 利用 `325M` 基础模型视素语义；`Streaming` 在线接收冻结 Teacher 蒸馏，**部署态 `0` 个 Teacher 参数** |
| **时频变换滤波器组** | `N_fft=512 (32 ms)`，`win=400 (25 ms)`，`hop=160 (10 ms)`，`center=True` | `CausalWOLASTFT`：`W=320 (20 ms)`，`H=160 (10 ms)`，`center=False`，左缓存 `160` 点，半正弦窗 | `center=True` 偷看 `+16 ms` 未来音频；半正弦 `320`-WOLA 仅 `10.0 ms` 合成延迟且无需包络除法 |
| **心理声学 ERB 子带拆分** | `48` 子带（`F=257 -> K=48`，`emb_dim=96`，前 `15` 带保持 `1-bin` `<= 468.75 Hz`） | `36` 子带（`F=161 -> K=36`，`emb_dim=64`，前 `14` 带保持 `1-bin` `<= 700 Hz`） | 保护男女声基频 $F_0$ 单频点谐波间隔，较全频点网格削减 `>5×` 时频序列算力 |
| **视觉 25Hz→100Hz 上采样** | 双端线性插值 `F.interpolate(..., mode="linear")` | 严格因果零阶保持 `repeat_interleave(4, dim=1)` | 线性插值偷看未来第 $k+1$ 帧视频 `+40.0 ms`；因果 ZOH 保证 `0.0 ms` 未来视频泄漏 |
| **时频核心建模块** | `6` 层 `TriPathRoPELocoformerBlock`（频内 `BiGRU` + `1D-RoPE` MHSA + `ConvSwiGLU`；时序 Macaron `ConvSwiGLU` + `1D-RoPE` MHSA） | `4` 层 `CausalSubbandGridBlock`（频内帧局部 `BiGRU` [0 时延]；时序单向 `UniGRU(hidden=128)`；左填充 `pad_left=2` 因果 `ConvSwiGLU`） | `RoPE` 自注意力赋予离线长窗全局视野；单向 `UniGRU` + 左填充深度卷积赋予流式 $O(1)$ 状态递推 |
| **抗漂移声纹记忆库** | `BidirectionalVerifiedSpeakerMemory(mem_dim=128, open_pvad=0.65, min_vis=0.40, min_cos=0.35)` | `CausalPinnedSpeakerMemory(mem_dim=96, momentum=0.94, open_pvad=0.65, min_vis=0.40, min_cos=0.30)` | `Large` 可回溯全窗提纯音色；`Streaming` 以不可变 `m_init` 校验写入并以 `50%` `m_init` 钉死读取 |
| **参数量 / 算力 / 延迟** | `~333.97M`（可训练 `9.46M`），`37.19 GMACs/s`，`12.0 s` OLA 窗 | **`~2.20M` 部署参数**（ONNX `9.682 MB`），**`4.37 GMACs/s`**，**`50.0 ms` 双模态锁步延迟** | 流式版部署体积缩小 `151×`，算力降低 `8.5×`，单核 Xeon CPU `RTF = 0.83 < 1.0` |

### 3.3 `UnboundedGLUCRMHead` 精确复数重构方程与内/外双层门限区分

在 `100 Hz` STFT 帧率上，`UnboundedGLUCRMHead`（`erb_bandsplit.py`）对实部掩码施加 **`+0.5` 恒等透传偏置**并配合 **`0.15` 有声乘性下限**，而对复数残差支路采用无下限 `pVAD` 门控：

$$\hat{Y}(t, f) = \big(0.15 + 0.85\,p_{\text{VAD},100\text{Hz}}(t)\big)\cdot\Big(\big(0.5 + M_r(t, f)\big) + j\,M_i(t, f)\Big)\cdot X(t, f) + p_{\text{VAD},100\text{Hz}}(t)\cdot\big(R_r(t, f) + j\,R_i(t, f)\big)$$

需严格区分两层阈值的作用域：
- **网络内部声纹记忆写入门限**：`open_pvad = 0.65` 与 `min_vis = 0.40`（控制 `speaker_memory.py` 何时允许更新目标说话人声纹锚点）；
- **推理外层波形施密特迟滞静音门限**：生产配置 `inference.hysteresis_open_thresh = 0.30`、`hysteresis_close_thresh = 0.14`、`min_hold_frames_25hz = 6`（`240 ms` 爆破音与瞬态保持窗，控制 `apply_causal_hysteresis_hold` 何时将确认静默区间波形物理归零）。

## 4. 目标锁定后唇部遮挡优雅降级架构（`full_occlusion / half_occlusion / turn_away`）

1. **三路径分层遮挡数据驱动（配对 `avtse-data-engine v2.1.0`）**：以 `post_lock_occlusion_prob = 0.65` 在保留前段可见发声锁定窗（`t < t_lock`）后，分层采样 `0.64–2.0s`、`2.0–5.04s`、`5.2–10.0s (>5s)` 的真实挖掘遮挡、保留上半脸双眼 `[0:0.50H]` 的合成物理遮挡物及掉帧冻结。
2. **因果 `lip_rel_head` 可靠度监督与训练期锁定后诱饵掩码**：
   - 两套视觉前端挂载因果 `lip_rel_head`（`Linear(fused_dim + 1, 64) -> GELU -> Linear(64, 1)`，末层偏置显式初始化为 `+2.0`），输出帧级可靠度 $c_{\text{vis}}(t) = P_{\text{frame}}(t)\cdot\sigma(z_{\text{rel}}(t))$，由 `MultiResSilenceAwareAVTSELoss` 以 $1 - s_{\text{occ}}(t)$ 施加 BCE 监督（`vis_rel_bce_weight = 0.20`）；
   - 训练期 `apply_training_post_lock_visual_mask`（`T >= 40` 时 `30%` 概率触发）将锁定后区间随机 `50%` 置零或 `50%` 替换为 `.detach()` 的静态历史诱饵帧（配 $c_{\text{vis}} \sim \mathcal{U}(0, 0.10)$），强迫分离器彻底忽略冻结嘴唇诱饵。
3. **$c_{\text{vis}}$ 门控 FiLM、$c_{\text{vis}} < 0.40$ 声纹记忆硬冻结与先读后写 6 维声纹锚定 `pVAD`**：
   - 视觉特征缩放为 $\mathbf{v}_{\text{gated}}(t) = c_{\text{vis}}(t)\,\mathbf{v}_{\text{raw}}(t)$，当 $c_{\text{vis}} \to 0$ 时阻断假闭嘴抑制；
   - 当 $c_{\text{vis}}(t) < 0.40$ 时，声纹记忆写入 100% 硬冻结，保护锁定原型不被旁人插话毒化；
   - `multimodal_pvad_head` 同时读取 `[aud_desc, v_gated, c_vis * vis_pvad, c_vis, mem_cos, has_pin]` 全部 6 路线索，在唇部不可见且 `has_pin == 1` 时无缝移交声纹亲和度接管。

## 5. 环境安装、`dev_a800_2gpus` 预训练模型绑定表与 `avtse-data-engine v2.1` 数据池对接规范

所有运行、测试、ONNX 验证与 Git 操作统一在双卡 A800 服务器（`dev_a800_2gpus`）上执行。**严禁将任何工作暂存目录、`TMPDIR` 或 `pytest --basetemp` 指向系统临时目录或内存盘**，统一置于代码仓本地或 `/root/group-shared/` 项目持久目录内：

```bash
source /root/miniforge3/bin/activate avtse-data-engine
mkdir -p /root/code/github_repos/avtse-trainer/.tmp /root/group-shared/voiceprint/work/avtse_trainer/scratch
export TMPDIR=/root/code/github_repos/avtse-trainer/.tmp

cd /root/code/github_repos/avtse-data-engine && pip install -e . --no-deps --no-build-isolation
cd /root/code/github_repos/avtse-trainer && pip install -e . --no-deps --no-build-isolation

ruff check src tests scripts
avtse-trainer-verify --config configs/streaming_a800.yaml
pytest --basetemp=/root/code/github_repos/avtse-trainer/.pytest_tmp -v
```

### `dev_a800_2gpus` 已核验预训练模型权重路径表

| 预训练组件 | `dev_a800_2gpus` 实测绑定绝对路径 | 用途说明 |
| :--- | :--- | :--- |
| **`AV-HuBERT Large` (`LRS3 + Vox2`)** | `/root/code/github_repos/MMS-LLaMA-fork/pretrained_models/avhubert/large_vox_iter5.pt` | 免 `fairseq` 原生加载器（`Large` 视觉主干 & `Streaming` 在线蒸馏冻结 Teacher） |
| **`DNSMOS ITU-T P.835` (`SIG/BAK/OVRL`)** | `/root/code/github_repos/DNS-Challenge/DNSMOS/DNSMOS/sig_bak_ovr.onnx` | `DNSMOSP835Scorer` 语音/背景/整体感知质量评测 |
| **`DNSMOS ITU-T P.808`** | `/root/code/github_repos/DNS-Challenge/DNSMOS/DNSMOS/model_v8.onnx` | `DNSMOSP835Scorer` P.808 综合主观音质评测 |
| **`ReDimNet2-Plus` (`192-D` SV)** | `/root/group-shared/voiceprint/annotation_v2_20261125/models_v80/redimnet2-plus-onnx/speaker/redimnet2_plus_fp32.onnx` | `ReDimNet2PlusSV` 提取语音与干净参考声纹余弦相似度（`redimnet_sim_cos`） |

## 6. 全量 YAML 配置参数逐项字典（覆盖全部 4 套配置文件）

仓库 `configs/` 下共包含 4 套分层 YAML 配置（均由 `avtse_trainer.config.load_trainer_config` 基于内置默认字典深度合并加载）：
- `configs/large_a800.yaml`：`AVRoGridNetLarge` 离线旗舰生产配置；
- `configs/streaming_a800.yaml`：`CausalAVSubbandStreamNet` 严格因果流式旗舰生产配置；
- `configs/default.yaml`：本地通用基础默认配置；
- `configs/dev_a800_2gpus.yaml`：`AVTFGridNetV2` 第一代消融基线参考配置。

| 配置节与参数键 | `large_a800.yaml` | `streaming_a800.yaml` | `default.yaml` | 精确物理含义与调参指南 |
| :--- | :--- | :--- | :--- | :--- |
| `experiment.{name, seed, output_dir}` | `av_rogridnet_large_v2_a800`, `2026` | `causal_av_subband_stream_v2_a800`, `2026` | `av_rogridnet_large_default`, `2026` | 实验标识、全局随机种子及 Checkpoint / `metrics.jsonl` 持久输出目录 |
| `model.arch` | `"av_rogridnet_large"` | `"causal_av_subband_stream"` | `"av_rogridnet_large"` | 模型注册表键（另支持消融基线 `"av_tfgridnet_v2"`） |
| `data.{train_curated_dirs, val_curated_dirs}` | `.../avtse_curated_v2/avspeech_{train,test}` | 同左 | `[]` | 说话人严格隔离的 `v2.1` 训练集与验证集资产根目录列表 |
| `data.admit_tiers` | `["TIER_GOLD", "TIER_SILVER"]` | 同左 | 同左 | 准入正样本等级集合（纯负例 `.neg.npz` 自动按说话人汇聚） |
| `data.{train_episode_min_s, train_episode_max_s, val_episode_s}` | `8.0, 12.0, 10.0` | `8.0, 12.0, 10.0` | `12.0, 16.0, 12.0` | 在线动态混音训练序列时长采样上下界与固定验证时长（秒） |
| `data.{train_epoch_length, val_epoch_length, batch_size, num_workers}` | `320, 64, 4, 4` | `320, 64, 4, 4` | `1000, 80, 4, 4` | 每轮虚拟样本数、单卡批大小与 DataLoader 并发工作进程数 |
| `data.mix_cfg.{sir_db_range, snr_db_range, interferer_count_probs}` | `[-5.0,10.0], [2.0,20.0], [0.85,0.15,0.0]` | 同左 | 继承引擎默认 | 透传覆盖 `LongFormAVTSEDataset` 的信干比、信噪比与干扰人分布 |
| `data.mix_cfg.{post_lock_occlusion_prob, visual_occlusion_prob, full_visual_dropout_prob, av_jitter_prob, av_jitter_max_frames}` | `0.65, 0.15, 0.08, 0.25, 1` | 同左 | 继承引擎默认 | 锁定后三路径分层遮挡概率（`65%`）及辅助视觉/微失步扰动强度 |
| `visual.{mode, avhubert_ckpt_path}` | `"dual_avhubert_face"`, `large_vox_iter5.pt` | `"causal_dual_student"`, `large_vox_iter5.pt` | `"dual_avhubert_face"`, `""` | 视觉路由模式（另支持 `"distilled_fullface_student"` 与 `"lip_only_avhubert"`） |
| `visual.{avhubert_output_layer, use_superb_layer_sum, freeze_avhubert, unfreeze_top_k_layers}` | `24, true, true, 0` | `18`（蒸馏目标层） | `24, true, true, 0` | `AV-HuBERT` 层数、SUPERB 24 层单纯形聚合开关与主干冻结策略 |
| `visual.{use_lora, lora_rank, lora_alpha}` | `true, 8, 16.0` | 不适用（学生端无 LoRA） | `true, 8, 16.0` | `AV-HuBERT` 全层自注意力 `q_proj/v_proj` 低秩适配参数 |
| `visual.{face_dim, fused_dim, distill_weight}` | `256, 384, 0.0` | `128, 192, 0.30` | `256, 384, 0.25` | 全脸通道维、融合视觉嵌入维及在线冻结 Teacher 蒸馏损失权重 |
| `separator.{n_fft, hop_length, win_length, n_erb_bands}` | `512, 160, 400, 48` | `320, 160, 320, 36` | `512, 160, 400, 48` | 时频变换窗口与 Glasberg-Moore 心理声学 ERB 子带数 |
| `separator.{emb_dim, num_blocks, lstm_hidden, attn_heads, dropout}` | `96, 6, 192, 4, 0.08` | `64, 4, 128, N/A, 0.05` | `96, 6, 192, 4, 0.08` | 子带嵌入维、前后总分离块数、循环单元隐藏维与多头注意力头数 |
| `separator.{memory_ema_momentum, memory_open_pvad, memory_freeze_pvad}` | `N/A, 0.65, N/A` | `0.94, 0.65, N/A` | `0.94, 0.65, 0.35` | 抗漂移声纹记忆 EMA 动量系数与高置信写入 `pVAD` 阈值 |
| `optim.{epochs, lr_separator, lr_visual_face, lr_avhubert_ft}` | `25, 1.2e-3, 1.2e-3, 2.5e-4` | `30, 1.5e-3, 1.5e-3, N/A` | `30, 1.0e-3, 1.0e-3, 1.5e-4` | 训练总轮数与差异化分组学习率（结合线性预热 + 余弦退火） |
| `optim.{weight_decay, warmup_steps, grad_clip_norm, amp_dtype, ema_decay, grad_accum_steps}` | `1e-2, 60, 5.0, "bfloat16", 0.995, 1` | 同左 | `1e-2, 300, 5.0, "bfloat16", 0.998, 1` | 解耦权重衰减（排除 Norm/Bias/LoRA）、预热步数、梯度裁剪、AMP 类型与 FP32 EMA |
| `loss.{stft_weight, stft_compress_exp, over_suppress_weight, silent_weight, silent_soft_floor, pvad_bce_weight, vis_rel_bce_weight}` | `0.60, 0.30, 0.45, 0.035, 10^-3.5, 0.65, 0.20` | 同左 | `0.60, 0.30, 0.35, 0.08, 10^-3.5, 0.25, 0.20` | 多分辨率压缩 STFT、CF-AVSS 防过抑制、静音软地板、`pVAD` 与唇部可靠度 BCE 权重 |
| `inference.{window_sec, hop_sec, hysteresis_open_thresh, hysteresis_close_thresh, min_hold_frames_25hz}` | `12.0, 6.0, 0.30, 0.14, 6` | `12.0, 6.0, 0.30, 0.14, 6` | `16.0, 8.0, 0.45, 0.25, 4` | 离线长序列半汉宁 OLA 滑窗/跳步秒数，以及外层施密特迟滞静音门开关阈值与保持帧数 |

## 7. 6 大 CLI 命令行工具与双卡流水线脚本完整参考手册

`pyproject.toml` 注册了 6 个标准化 CLI 命令入口（在 `scripts/` 下配有对应模块化脚本封装）：

1. **`avtse-train`（`avtse_trainer.cli:main_train` / `scripts/train.py`）**：
   - 参数：`--config YAML`、`--set key.sub=val`（可多次传入点分覆盖）、`--max-steps-per-epoch INT`。自动检测 `torchrun` DDP 环境变量或单卡运行。
2. **`avtse-eval`（`avtse_trainer.cli:main_eval` / `scripts/evaluate.py`）**：
   - 参数：`--config YAML`、`--checkpoint PT`、`--max-batches 20`、`--set key.sub=val`。加载 EMA 权重快速输出验证集四态指标与 `composite_score`。
3. **`avtse-infer`（`avtse_trainer.cli:main_infer` / `scripts/infer_long_video.py`）**：
   - 参数：`--config YAML`、`--checkpoint PT`、`--video MP4`（必填）、`--audio WAV`、`--out-wav WAV`（必填）、`--face-x FLOAT`、`--face-y FLOAT`。对任意长视频自动执行人脸追踪防抖、离线半汉宁 OLA 或严格因果 `40 ms` 流式目标语音提取（流式模式自动卸载 Teacher）。
4. **`avtse-benchmark`（`avtse_trainer.cli:main_benchmark`）**：
   - 参数：`--config YAML`（必填）、`--checkpoint PT`、`--max-batches 40`、`--occlusion-batches 12`、`--no-occlusion-eval`、`--out-json JSON`、`--dnsmos-primary ONNX`、`--dnsmos-p808 ONNX`、`--redimnet-onnx ONNX`、`--set key.sub=val`。输出完整硬件算力/RTF/因果审计、四态分离与静音指标、`STOI/ESTOI`、零异常吞没 `DNSMOS P.835/P.808`、`ReDimNet2-Plus SIM-cos` 及 `3×3` 锁定后遮挡保持率矩阵。
5. **`avtse-export-onnx`（`avtse_trainer.cli:main_export_onnx`）**：
   - 参数：`--config YAML`（必填）、`--checkpoint PT`、`--out-onnx ONNX`（必填）、`--mode {auto,streaming_step_40ms,streaming_batch,offline_window}`、`--opset 17`、`--verify-steps 25`、`--set key.sub=val`。导出纯实数 `opset 17` ONNX 图并执行静态零复数审计与 ORT 数值等价核验，同时生成 `<stem>.onnx.meta.json`。
6. **`avtse-trainer-verify`（`avtse_trainer.cli:main_verify` / `scripts/verify_trainer_e2e.py`）**：
   - 参数：`--config YAML`、`--set key.sub=val`。一键验证数据加载、单步前反向训练、验证以及 `12 s` 长序列 OLA / 因果流式推理全链路闭环。
7. **双卡阶段三编排与中文报告渲染脚本**：
   - `scripts/run_stage3_dual_a800_pipeline.py`：在项目持久目录 `/root/group-shared/voiceprint/work/` 下编排 6-Worker 说话人隔离冷库提纯、双卡并行训练（`GPU 0: Large`、`GPU 1: Streaming`）、全量基准评测与流式 `opset 17` ONNX 导出。
   - `scripts/generate_stage3_docs.py`：读取 `stage3_v21_summary.json` 自动渲染中文 Markdown 实测基准表。

```bash
mkdir -p /root/group-shared/voiceprint/work/avtse_trainer/scratch
export TMPDIR=/root/group-shared/voiceprint/work/avtse_trainer/scratch

# 双卡 A800 DDP 分布式训练示例
torchrun --nproc_per_node=2 --master_port=29511 "$(command -v avtse-train)" --config configs/large_a800.yaml
torchrun --nproc_per_node=2 --master_port=29511 "$(command -v avtse-train)" --config configs/streaming_a800.yaml
```

## 8. 训练机制、有符号 `composite_score` 选模公式及 `-30.0 dB` 全零静音防虚高 `SI-SDR` 守卫

### 8.1 有符号 `composite_score` 选模准则与严格 `>` 平局保早规则

验证集中 `silent_esr_db` 定义为**正值静音能量压制增益** $\mathrm{ESR}_{\text{silent}} = 10\log_{10}(\|x_{\text{mix,sil}}\|_2^2 / \|\hat{y}_{\text{sil}}\|_2^2) > 0$（dB，值越大越干净），`fer` $\in [0.0, 1.0]$ 为小数比例误提取率。`AVTSETrainer` 采用物理方向严格对齐且带 `+35.0 dB` 防坍缩封顶的综合选模得分，并以严格大于号 `>` 更新 `best.pt`（防止封顶平局时后期退化轮次覆盖早期最优轮次）：

$$\mathrm{CompositeScore}_{\text{v2}} = \mathrm{SI\text{-}SDRi}_{\text{active}}\,(\text{dB}) + 0.12 \cdot \min\!\big(\max(\mathrm{ESR}_{\text{silent}}\,(\text{dB}), -20.0), 35.0\big) - 2.5 \cdot \mathrm{FER}$$

### 8.2 `-30.0 dB` 全零静音防虚高 `SI-SDR` 评测守卫（`profiler_and_eval.py::_si_sdr_db`）

在对历史 v1 训练日志做逐轮法医级复盘时发现：当早期旧版 `0.015` 掩码下限导致模型坍缩为全零静音输出时，旧式 `(0 + eps) / (0 + eps) = 1.0 -> 0.0 dB` `SI-SDR` 计算会在负信干比混合基线（如 `-2.353 dB`）上给出 `+2.353 dB` 的虚假正 `SI-SDRi`（详见 [`docs/05_BENCHMARK_AND_COMPOSITE_AUDIT.md`](docs/05_BENCHMARK_AND_COMPOSITE_AUDIT.md)）。现已在 `profiler_and_eval.py::_si_sdr_db` 中与上游数据引擎同步实施零能量硬守卫：一旦估计波形能量 $e_{\hat{s}} \le \max(10^{-12}, 10^{-10} e_s)$ 或目标投影退化，强制返回 **`-30.0 dB`**，并由 `test_profiler_si_sdr_penalizes_all_zero_mute_estimate` 单元测试永久锁定。

## 9. 全量评测体系：四态声学指标、零异常吞没 `DNSMOS/ReDimNet2` 及 `3×3` 锁定后遮挡保持率矩阵

- **零异常吞没硬约束**：`evaluate_model_full_benchmark` 直接实例化 `DNSMOSP835Scorer` 与 `ReDimNet2PlusSV`，严禁任何 `try ... except` 吞没导入或模型路径缺失错误（由 AST 语法树扫描测试 `test_no_bare_except_anywhere_and_no_try_swallow_in_eval` 强制守护）。
- **早期历史核验 JSON 实事求是声明**：历史归档的 `benchmark_{large,streaming}_dnsmos_sv_verified.json` 系基于返工前保存的**早期未收敛/旧公式退化历史 checkpoint（Epoch 2 / step 120 与 Epoch 24 / step 1440）**重跑生成，其中流式 `active_si_sdri_db = -1.3150 dB` 为负值、`redimnet_sim_cos` 低于混合基线，**仅用于证实 ONNX 评分器链路真实执行产出非空数值，绝不代表模型收敛分离效果**。
- **`3×3` 锁定后唇部遮挡反事实配对矩阵（`evaluate_post_lock_occlusion_matrix`）**：固定前 `2.0 s`（`50` 帧）可见发声锁定窗，对同一输入自第 `50` 帧起确定性施加 `full_occlusion`（保留上半脸眼部 `[0:50%H]`）、`half_occlusion` 与 `turn_away`，在 **`0_2s`（`0–2 s`）**、**`2_5s`（`2–5 s`）**、**`gt_5s`（`>5 s`）** 三个锁定后时间桶内配对统计 `unoccluded_si_sdri_db`、`occluded_si_sdri_db`、`delta_si_sdri_db` 与 **`si_sdri_retention_pct`（`%`）**。

## 10. 纯实数 `opset 17` ONNX 导出与 Python `onnxruntime` 实时 `40 ms` 循环接入指南

`engine/onnx_export.py` 将全部复数频谱变换替换为精确 `float32` 实矩阵/实卷积投影（流式 `320` 点 `RealDFTMatrix` + 无 `Unfold` 算子的 `Reshape + Slice + Concat` 50% 重叠切帧；离线 `512` 点 `RealCenteredSTFT512`），经 `verify_pure_real_onnx_graph` 静态扫描确保 **`Complex64/128` 张量数 = `0`**、**`DFT/STFT` 算子数 = `0`**，并在 `dev_a800_2gpus` 上完成生产流式模型实测导出（`onnx_size_mb = 9.682 MB`，`num_nodes = 3,781`，25 步 ORT 自回归最大波形误差 **`4.4703e-8`**，`pVAD` 最大误差 **`5.9605e-8`**）。

```bash
avtse-export-onnx \
  --config configs/streaming_a800.yaml \
  --checkpoint /root/group-shared/voiceprint/exp/avtse_trainer/causal_av_subband_stream_v2_a800/best.pt \
  --mode streaming_step_40ms \
  --opset 17 \
  --verify-steps 25 \
  --out-onnx ./exports/causal_av_subband_stream_step40ms.onnx
```

### 生产级 `40 ms` 有状态 `onnxruntime` 实时流式循环（17 输入 / 18 输出）

> **内存布局警示**：`video_frame_112` 要求通道优先的 5D `float32` 张量 `(1, 1, 3, 112, 112)`（取值 `[0.0, 1.0]`）。务必对 `(112, 112, 3)` HWC 图像执行 `np.transpose(crop_f32, (2, 0, 1))[None, None, ...]`，严禁直接 `reshape`！`num_blocks = 4` 时共包含 `7 + 2 * 4 = 15` 个状态张量（恒定 `375,300 Bytes = 366.50 KiB`）。

```python
import numpy as np
import onnxruntime as ort

STATE_NAMES = [
    "ana_cache", "syn_cache",
    "vis_tcn_cache_0", "vis_tcn_cache_1",
    "early_gru_h_0", "early_conv_c_0", "early_gru_h_1", "early_conv_c_1",
    "late_gru_h_0", "late_conv_c_0", "late_gru_h_1", "late_conv_c_1",
    "mem_init", "mem_ema", "mem_has_init",
]

sess = ort.InferenceSession("exports/causal_av_subband_stream_step40ms.onnx", providers=["CPUExecutionProvider"])
states = {inp.name: np.zeros(inp.shape, dtype=np.float32) for inp in sess.get_inputs()[2:]}

for t in range(num_frames_25hz):
    crop_5d = np.transpose(face_hwc_float01[t], (2, 0, 1))[None, None, ...].astype(np.float32)
    feed = {
        "audio_chunk_640": mix_pcm_16k[t * 640 : (t + 1) * 640].reshape(1, 640).astype(np.float32),
        "video_frame_112": crop_5d,
        **states,
    }
    outs = sess.run(None, feed)
    est_pcm_640, pvad_prob_25hz, vis_prior_25hz = outs[:3]
    states = dict(zip(STATE_NAMES, outs[3:]))
```

## 11. 算法延迟严格数学证明与 `dev_a800_2gpus` 实测硬件算力 / RTF / 因果扰动基准表

对于 `CausalAVSubbandStreamNet`（窗长 $W = 320 = 20.0\text{ ms}$，跳步 $H = 160 = 10.0\text{ ms}$，半正弦窗 $w[n] = \sin(\pi(n+0.5)/320)$ 严格满足 $w^2[n] + w^2[n+160] \equiv 1.0$，零音频/视频未来前瞻）：
- **WOLA 重叠相加合成延迟**：$\Delta_{\text{WOLA}} = (W - H) / f_s = 160 / 16000 = \mathbf{10.0\text{ ms}}$；
- **`25 fps` 音画整帧锁步双模态算法总延迟**：$\Delta_{\text{bimodal}} = T_{\text{video}} + \Delta_{\text{WOLA}} + 0 = 40.0 + 10.0 = \mathbf{50.0\text{ ms}} \le 100.0\text{ ms}$；
- **端到端物理响应延迟**（$\Delta_{\text{bimodal}} + 40.0\text{ ms} \times \mathrm{RTF}$）：A800 GPU 上为 **`50.76 ms`**（`RTF = 0.019`），单线程 Xeon CPU 上为 **`83.20 ms`**（`RTF = 0.83 < 1.0`）。

| 实测复杂度与实时性指标（`dev_a800_2gpus`） | `AVRoGridNetLarge` (`large_a800.yaml`) | `CausalAVSubbandStreamNet` (`streaming_a800.yaml`) |
| :--- | :--- | :--- |
| **总参数量 / 部署参数量** | `~333.97 M`（可训练 `9.46 M`，增量权重 `~151.7 MB`） | **`~2.20 M` 部署参数**（`0` Teacher 参数，ONNX `9.682 MB`） |
| **端到端乘加运算量（视觉 + 分离器）** | **`37.19 GMACs/s`** | **`4.37 GMACs/s`** |
| **NVIDIA A800 批推理 `RTF` (`B=1`)** | **`0.029`**（超实时 `34×`） | **`0.019`**（超实时 `52×`） |
| **单线程 Xeon 8336C CPU `RTF` (`num_threads=1`)** | `1.42`（离线） | **`0.83`**（单核 CPU 实时 `< 1.0`） |
| **未来随机扰动因果泄漏最大误差** | 双向非因果（`N/A`） | **`0.0`**（逐比特严格零未来泄漏） |
| **全序列前向 vs `step_40ms()` 最大绝对误差** | 不适用 | **`9.87e-8`**（`< 1e-6`） |
| **`opset 17` ONNX 25 步 ORT 自回归最大误差** | `< 5.0e-4`（`RealCenteredSTFT512`） | **`4.47e-8`**（`< 5e-5`） |

## 12. 12 个深度技术问答（FAQ）与端到端可复现性核查清单

### 12.1 12 个深度技术问答（FAQ）

**Q1：为什么 `UnboundedGLUCRMHead` 要给 `M_r` 加 `+0.5` 偏置并使用 `0.15 + 0.85 * pVAD` 内部下限，而不是 `0.015` 下限？**
答：零均值权重初始化下第 0 步 `out[:, 0] ≈ 0`；若乘以 `0.015` 下限则初始输出直接衰减 `-36 dB`，恰好落入 `-35 dB` 静音软地板零梯度死区，诱导网络将 `pVAD` 压向 `0` 陷入全静音坍缩。`0.5 + M_r` 配合 `0.15` 内部有声下限保证第 1 步即有健康梯度，而确认静默区间在推理外层由 `apply_causal_hysteresis_hold` 彻底物理置零。

**Q2：当目标说话人锁定后被手掌或麦克风完全挡住嘴唇长达 8 秒时，模型如何持续提取不中断？**
答：锁定期已将目标声纹钉入 `m_init`（`has_pin = 1`）。挡嘴发生时 `lip_rel_head` 输出 $c_{\text{vis}}(t) \to 0$：(1) 视觉 FiLM 输入乘 $c_{\text{vis}}$ 归零，消除假闭嘴抑制；(2) `c_vis < 0.40` 令记忆写入 100% 冻结；(3) 6 维 `multimodal_pvad_head` 读取声纹余弦亲和度 $\cos(\mathbf{e}_t, \mathbf{m}_{\text{pinned}})$ 维持高 `pVAD` 连续提取。

**Q3：如果遮挡期间目标说话人停顿换气、同时旁人大声插话，声纹记忆会被旁人污染吗？**
答：绝对不会。因为 $c_{\text{vis}} < 0.40$ 期间记忆写入门恒为 `0`，且写入准入余弦严格对比**永久不可变的初值锚点 `m_init`**（而非动态 `m_ema`）；旁人插话时与 `m_pinned` 余弦骤降，`pVAD` 跌破 `0.14`，度过 `240 ms` 保持期后即被外层迟滞门彻底压零。

**Q4：为什么 `CausalWOLASTFT` 在 `v2.1` 中将 `Tensor.unfold` 改写为 `Reshape + Slice + Concat`？**
答：PyTorch `buf.unfold(-1, 320, 160)` 在导出 ONNX `opset 17` 时会生成复杂的跨步切片或不支持的 `Unfold` 符号节点，在单步流式与动态批模式下触发 ONNX `ShapeInferenceError`；将其等价改写为 `view(B, -1, 160)` 后对相邻半窗 `cat([hops[:, :-1], hops[:, 1:]], dim=-1)`，数学结果逐位完全相等且 100% 由标准 `Reshape + Slice + Concat` 算子组成。

**Q5：为什么 `Streaming` 配置里写了 `avhubert_ckpt_path`，但部署参数只有 `2.20M`（0 个 `AV-HuBERT` 参数）？**
答：`DualStreamVisualFrontend` 将冻结 Teacher 装在普通 Python 列表 `self._distill_teacher = [teacher]` 中绕过 `nn.Module` 参数树，且仅在 `self.training == True` 时计算蒸馏损失；推理与导出 ONNX 时自动置空路径并剥离蒸馏投影头。

**Q6：为什么 `AVRoGridNetLarge` 保存的 `.pt` 权重只有 `~151.7 MB` 而不是 `~1.4 GB`？**
答：当 `freeze_avhubert: true` 时，`AVTSETrainer.save_checkpoint` 自动启用 `delta_avhubert = True`，仅序列化可训练的 `Rank-8 LoRA`、24 层 SUPERB 聚合权重、全脸支路与分离器参数。

**Q7：为什么频谱变换与损失函数必须显式包裹 `torch.amp.autocast(enabled=False)`？**
答：`bfloat16` 仅有 7 位尾数，复数 FFT 相位累加、$|S|^{0.3}$ 在零点处的幂导数以及 `10*log10` 静音比值在全静音 Batch 上极易欠溢/上溢产生 `NaN`；频谱前端与损失显式固定 `float32`，主干矩阵乘使用 `bfloat16`，兼顾吞吐与绝对数值稳定。

**Q8：为什么 ONNX 导出使用 `RealDFTMatrix` 与 `RealCenteredSTFT512` 而不直接导出原生 `DFT`？**
答：原生 ONNX `DFT` 依赖 `Complex64` 张量，在 TensorRT FP16、CoreML 与众多端侧 NPU 上直接报错不支持。纯实数矩阵与 1D 卷积基底使导出的计算图 100% 由标准 `float32` 实数算子构成，25 步自回归误差仅 `4.47e-8`。

**Q9：如何从数学和实验上证明 `CausalAVSubbandStreamNet` 绝对零未来信息泄漏？**
答：`test_streaming_causality_and_equivalence.py` 将序列中点 $t_0$ 之后的所有音视频替换为大幅随机高斯噪声，实测已定稿前缀区间的最大波形差值严格等于 **`0.0`**，且批前向与 `step_40ms()` 逐步递推最大误差 `< 1e-7`。

**Q10：为什么 `_si_sdr_db` 必须对全零静音输出返回 `-30.0 dB`？**
答：防止 `(0+eps)/(0+eps) = 0.0 dB` 在负信干比混合音频上算出虚假正 `SI-SDRi`，确保只有真实恢复出目标语音相位的模型才能获得正分。

**Q11：为什么严禁在评测代码中使用 `try ... except` 包裹 `DNSMOSP835Scorer` 和 `ReDimNet2PlusSV`？**
答：早期曾因类名拼写错误被宽泛 `except` 静默吞没而漏出指标；现由 AST 语法树单测强制扫描全仓零裸 `except` 且评测主函数零异常吞没，任何权重路径错误立即快速失败（Fail-Fast）。

**Q12：在 `dev_a800_2gpus` 上训练与测试的临时文件目录规范是什么？**
答：所有 `TMPDIR`、暂存目录与 `pytest --basetemp` 必须置于仓库本地（`.tmp`、`.pytest_tmp`）或 `/root/group-shared/voiceprint/work/` 持久项目目录内，严禁使用系统临时目录或内存盘。

### 12.2 端到端可复现性核查清单（Checklist）

- [ ] **1. 硬件与目录合规预检**：在 `dev_a800_2gpus` 上运行 `nvidia-smi` 确认双卡空闲，`TMPDIR` 指向项目目录内。
- [ ] **2. 静态检查与全量单测**：执行 `ruff check src tests scripts`、`avtse-trainer-verify` 与 `pytest --basetemp=/root/code/github_repos/avtse-trainer/.pytest_tmp -q`（确认 `36/36` 全绿）。
- [ ] **3. 数据池血缘核验**：检查训练与测试目录 `.done.json` 中 `pipeline_version == "2.1.0"`、`engine_git_dirty == false` 且训练/验证说话人零重叠。
- [ ] **4. 双模型训练与选模核验**：运行 `avtse-train` 训练 `large_a800.yaml` 与 `streaming_a800.yaml`，确认 `metrics.jsonl` 记录正向 `composite_score` 并产出 `best.pt`。
- [ ] **5. 四态 + 感知 + `3×3` 遮挡全量评测**：运行 `avtse-benchmark` 确认非空产出四态指标、`STOI/ESTOI`、`DNSMOS`、`ReDimNet2 SIM-cos` 及 `3×3` 遮挡保持率矩阵。
- [ ] **6. 纯实数 ONNX 导出核验**：运行 `avtse-export-onnx --mode streaming_step_40ms --verify-steps 25`，核实 `.onnx.meta.json` 中 `zero_complex_tensors: true`、`zero_dft_ops: true`、`ort_max_abs_wav_err < 5e-5`。

## 13. 仓库完整目录树、9 个测试文件（36 项单测）回归矩阵与专题白皮书导读索引

```text
avtse-trainer/
├── pyproject.toml                                         # 包定义与 6 大 CLI 入口声明
├── README.md                                              # 全中文主工程与架构白皮书（本文档）
├── configs/
│   ├── default.yaml                                       # 通用默认配置
│   ├── dev_a800_2gpus.yaml                                # AVTFGridNetV2 第一代消融基线参考配置
│   ├── large_a800.yaml                                    # 离线旗舰 AVRoGridNetLarge 双卡 A800 生产配置
│   └── streaming_a800.yaml                                # 流式旗舰 CausalAVSubbandStreamNet 双卡 A800 生产配置
├── docs/
│   ├── 01_SOTA_SURVEY_2022_2026.md                        # 2022–2026 文献全景调研与源码落地映射白皮书
│   ├── 02_FOUR_ROUND_CRITICAL_REFLECTION.md               # 五轮架构批判性反思与全库代码缺陷根治台账
│   ├── 03_LARGE_AND_STREAMING_ARCHITECTURES.md            # 双版本架构数学推导、ERB 分区、逐层张量追踪与损失规范
│   ├── 04_OCCLUSION_DEGRADATION_AND_ONNX_DEPLOYMENT.md    # 锁定后唇部遮挡优雅降级、3x3 评测与纯实数 Opset-17 ONNX 规范
│   └── 05_BENCHMARK_AND_COMPOSITE_AUDIT.md                # 双卡复杂度、选模与零输出 SI-SDR 法医审计及 36 项单测全清单
├── scripts/
│   ├── train.py                                           # avtse-train 脚本入口封装
│   ├── evaluate.py                                        # avtse-eval 脚本入口封装
│   ├── infer_long_video.py                                # avtse-infer 长视频提取脚本入口封装
│   ├── verify_trainer_e2e.py                              # avtse-trainer-verify 冒烟验证脚本入口封装
│   ├── run_stage3_dual_a800_pipeline.py                   # 阶段三双卡 A800 提纯+双模型实训+全量基准+ONNX 编排流水线
│   └── generate_stage3_docs.py                            # 阶段三实测 JSON 自动渲染中文 Markdown 基准报告工具
├── src/avtse_trainer/
│   ├── cli.py                                             # 6 大统一命令行入口实现
│   ├── config.py                                          # 分层 YAML 配置合并与 --set 点分键值覆盖引擎
│   ├── data/
│   │   └── curated_datamodule.py                          # 说话人严格隔离 .npz/.neg.npz 资产池扫描与 DDP DataLoader
│   ├── models/
│   │   ├── factory.py                                     # MODEL_REGISTRY 模型注册表工厂
│   │   ├── avhubert_native.py                             # 零 fairseq 原生 AV-HuBERT + 24 层 SUPERB 单纯形聚合 + Rank-8 LoRA
│   │   ├── causal_visual_student.py                       # 严格因果双流全脸+唇部 2D-ConvNeXt + 左填充扩张 TCN + lip_rel_head
│   │   ├── visual_frontend.py                             # 4 模式视觉路由、对称适配器、lip_rel_head 与在线冻结蒸馏
│   │   ├── causal_wola_stft.py                            # 20ms/10ms 半正弦零前瞻因果 WOLA（无 Unfold 切帧）+ RealDFTMatrix
│   │   ├── erb_bandsplit.py                               # Glasberg-Moore ERB 子带拆分、FeatureRMSNorm 与 UnboundedGLUCRMHead
│   │   ├── rope_blocks.py                                 # 1D-RoPE 多头自注意力、Macaron ConvSwiGLU 与三路径 Locoformer 块
│   │   ├── speaker_memory.py                              # 双向两遍校验声纹记忆、因果非对称钉死声纹记忆与锁定后诱饵掩码
│   │   ├── large_rogridnet.py                             # 离线旗舰 AVRoGridNetLarge（48 带 ERB + 两阶段 6 维声纹锚定 pVAD）
│   │   ├── streaming_subband.py                           # 流式旗舰 CausalAVSubbandStreamNet（36 带 ERB + step_40ms 状态递推）
│   │   └── tfgridnet_avtse.py                             # 第一代消融参考基线 AVTFGridNetV2
│   ├── losses/
│   │   └── multires_silence_loss.py                       # 显式 FP32 混合 SDR + 三分辨率压缩复数谱 + 防过抑制 + 静音与可靠度损失
│   └── engine/
│       ├── trainer.py                                     # bf16 DDP 训练器、解耦 AdamW、预热 EMA、增量权重与严格 > 选模
│       ├── inference.py                                   # 离线半汉宁 OLA 长音频提取、因果 40ms 流式提取与施密特迟滞门
│       ├── profiler_and_eval.py                           # 四态 + STOI/ESTOI + 快速失败 DNSMOS/ReDimNet2 + 3x3 遮挡 + -30dB 守卫
│       └── onnx_export.py                                 # 纯实数 Opset-17 三模式 ONNX 导出器与 25 步 ORT 自回归等价验证器
└── tests/                                                 # 全部 9 个真实回归测试模块（共 36 项单元测试）
    ├── test_avhubert_and_dual_visual.py                   # (2 项) 免 fairseq AV-HuBERT 权重往返与三模式双流视觉前端测试
    ├── test_erb_and_large_rogridnet.py                    # (5 项) ERB 精确频宽划分、无界 GLU 头、SUPERB/RoPE、双向记忆与 Large OLA 测试
    ├── test_eval_dnsmos_redimnet_regression.py            # (3 项) AST 零裸 except 扫描、缺失权重快速失败与真实 DNSMOS/ReDimNet2 测试
    ├── test_multires_loss_datamodule_and_profiler.py      # (6 项) 防过抑制损失、迟滞保持门、.neg.npz 隔离、EMA/梯度累积与 -30dB 零输出守卫测试
    ├── test_occlusion_degradation_and_matrix.py           # (2 项) 锁定后遮挡记忆硬冻结、因果无损与 3x3 遮挡保持率矩阵测试
    ├── test_onnx_export.py                                # (2 项) 流式 step_40ms 25 步 ORT 等价与批流式/离线大模型零复数 ONNX 导出测试
    ├── test_streaming_boundary_and_amp.py                 # (9 项) 跨块状态连续性、非法模式拦截、蒸馏头剥离、MACs 对比与首帧零泄漏测试
    ├── test_streaming_causality_and_equivalence.py        # (5 项) WOLA 完美重构、视觉/全网随机扰动零未来泄漏、step_40ms 等价与零 Teacher 部署测试
    └── test_tfgridnet_trainer_and_ola.py                  # (2 项) 基线锚定记忆冻结与 AVTFGridNetV2 训练/验证/OLA 回归测试
```

### 深度专题技术白皮书导读索引

1. **[`docs/01_SOTA_SURVEY_2022_2026.md`](docs/01_SOTA_SURVEY_2022_2026.md)**：2022–2026 长时与实时流式音视频目标说话人提取全景文献调研与 18 项源码模块落地映射
2. **[`docs/02_FOUR_ROUND_CRITICAL_REFLECTION.md`](docs/02_FOUR_ROUND_CRITICAL_REFLECTION.md)**：五轮架构批判性反思与全代码库 21 项隐蔽缺陷（因果泄漏、去 `Unfold`、掩码下限、选模符号与零输出骗分）根治台账
3. **[`docs/03_LARGE_AND_STREAMING_ARCHITECTURES.md`](docs/03_LARGE_AND_STREAMING_ARCHITECTURES.md)**：`AVRoGridNetLarge` 与 `CausalAVSubbandStreamNet` 数学推导、`48/36` 带 ERB 频宽全表、逐层张量追踪与 `375,300 Bytes` 状态证明
4. **[`docs/04_OCCLUSION_DEGRADATION_AND_ONNX_DEPLOYMENT.md`](docs/04_OCCLUSION_DEGRADATION_AND_ONNX_DEPLOYMENT.md)**：目标锁定后唇部遮挡五阶段状态机、非对称声纹记忆、`3×3` 反事实评测与纯实数 `opset 17` 三模式 ONNX 部署规范
5. **[`docs/05_BENCHMARK_AND_COMPOSITE_AUDIT.md`](docs/05_BENCHMARK_AND_COMPOSITE_AUDIT.md)**：双卡 A800 算力基准、`composite_score` 逐轮选模对比、历史流式零输出 `+2.353 dB` 法医归因、早期 Checkpoint 声明与 36 项单测全表
