> **文档导航**：[返回仓库主文档 (`../README.md`)](../README.md) · [01. 2022–2026 前沿文献调研与架构映射](01_SOTA_SURVEY_2022_2026.md) · [上一篇：02. 五轮架构批判性反思与缺陷根治台账](02_FOUR_ROUND_CRITICAL_REFLECTION.md) · **当前：03. 双版本架构数学推导与张量规范** · [下一篇：04. 锁定后唇部遮挡降级与纯实数 ONNX 部署](04_OCCLUSION_DEGRADATION_AND_ONNX_DEPLOYMENT.md) · [05. 双卡基准评测与选模法医审计](05_BENCHMARK_AND_COMPOSITE_AUDIT.md)

# 03. 双版本模型架构数学推导、逐层张量维度追踪与多分辨率静音感知损失规范

本白皮书与 `src/avtse_trainer/models/` 及 `src/avtse_trainer/losses/multires_silence_loss.py` 生产源码逐参数严格对齐，完整给出 **离线极限性能版 `AVRoGridNetLarge`**、**低延迟严格因果流式版 `CausalAVSubbandStreamNet`** 以及**消融基线 `AVTFGridNetV2`** 的架构规格、Glasberg & Moore (1990) 心理声学 `48 / 36` 子带精确频点划分全表、`B=2, T_f=100`（`4.0 s`）端到端逐层张量维度追踪大表、半正弦因果 WOLA 无 `Unfold` 切帧与 `375,300 Bytes` 状态内存证明，以及 7 项联合损失体系。

## 1. 三套注册模型架构全景规格对照

| 规格维度 | `AVRoGridNetLarge`（离线旗舰 `Large`） | `CausalAVSubbandStreamNet`（流式旗舰 `Streaming`） | `AVTFGridNetV2`（第一代消融基线） |
| :--- | :--- | :--- | :--- |
| **源码文件与注册键** | `models/large_rogridnet.py` (`"av_rogridnet_large"`) | `models/streaming_subband.py` (`"causal_av_subband_stream"`) | `models/tfgridnet_avtse.py` (`"av_tfgridnet_v2"`) |
| **生产配置文件** | `configs/large_a800.yaml` | `configs/streaming_a800.yaml` | `configs/dev_a800_2gpus.yaml` |
| **视觉主干 (`visual.mode`)** | `"dual_avhubert_face"`：免 `fairseq` `AV-HuBERT Large`（24 层 SUPERB 聚合 + 全 24 层 `Rank-8 LoRA` + 对称适配器）+ 全脸编码器（`face_dim=256, fused_dim=384`）+ `lip_rel_head` | `"causal_dual_student"`（`CausalDualFaceLipStudent`）：帧独立双路 `112×112` 全脸 + `88×88` 唇部 2D-ConvNeXt + 2 层左填充扩张 TCN（`face_dim=128, fused_dim=192`）+ `lip_rel_head`（在线蒸馏，**部署期 0 Teacher 参数**） | `"dual_avhubert_face"`（单第 18 层输出 + `Rank-8 LoRA`，无 `lip_rel_head` 遮挡门控） |
| **频谱变换滤波器组** | `N_fft=512 (32 ms)`, `win=400 (25 ms)`, `hop=160 (10 ms)`, `center=True`（ONNX 切换为 `RealCenteredSTFT512`） | **严格因果 `CausalWOLASTFT`**：`N_fft=320 (20 ms)`, `win=320`, `hop=160 (10 ms)`, `center=False`, 左历史缓存 `160` 点，半正弦窗（ONNX 切换为 `RealDFTMatrix`） | `N_fft=512`, `win=400`, `hop=160`, `center=True` |
| **频带表征与压缩** | `48` 带心理声学 ERB（`F=257 -> K=48, emb_dim=96`） | `36` 带心理声学 ERB（`F=161 -> K=36, emb_dim=64`） | 均匀步长 `Conv2d(stride=(1, 4))`（`F=257 -> F_c=65`） |
| **`25 Hz → 100 Hz` 对齐** | 双向线性插值 `F.interpolate(..., mode="linear")` | **严格因果零阶保持 `repeat_interleave(4, dim=1)`（`0.0 ms` 视频前瞻）** | 双向线性插值 |
| **时频分离核心块** | `6` 层（前 3 + 后 3）`TriPathRoPELocoformerBlock`（`emb_dim=96, hidden=192, heads=4`：频带 BiGRU + `1D-RoPE` MHSA + `ConvSwiGLU`；时序 Macaron `ConvSwiGLU` + `1D-RoPE` MHSA；$c_{\text{vis}}$ 门控 FiLM） | `4` 层（前 2 + 后 2）`CausalSubbandGridBlock`（`emb_dim=64, hidden=128`：频带帧内 BiGRU [0 时延] + 时序单向 `UniGRU` + 左填充 `pad_left=2` 256 通道 GLU `ffn_dw` + $c_{\text{vis}}$ 门控 FiLM） | `6` 层 `_TFGridNetLiteBlock`（频内/跨帧双路径 BiGRU + 单头时序自注意力） |
| **声纹抗漂移记忆与 `pVAD`** | 两遍余弦校验 `BidirectionalVerifiedSpeakerMemory(128)` + 两阶段 6 路 `multimodal_pvad_head(516->128->1)` | 单步非对称 `CausalPinnedSpeakerMemory(96)`（写入对比不可变 `m_init`，读取对比 `m_pinned`）+ 先读后写 6 路 `multimodal_pvad_head(292->96->1)` | 单阈值 `AnchoredSpeakerMemoryBank`（无 $c_{\text{vis}}$ 遮挡锁与余弦校验） |
| **复数谱输出重构头** | `UnboundedGLUCRMHead`：$(0.15 + 0.85 p)((0.5 + M_r) + j M_i) X + p(R_r + j R_i)$ | `UnboundedGLUCRMHead`（与离线版数学同构） | 有界双曲正切 `2.0 * tanh(...)` |
| **部署参数 / 算力 / 延迟** | `~333.97M`（可训练 `9.46M`），`37.19 GMACs/s`，`12.0 s` OLA 窗 | **`~2.20M` 部署参数**，**`4.37 GMACs/s`**，**`10.0 ms` WOLA / `50.0 ms` 双模态锁步** | `~331M`，离线 OLA 窗 |

## 2. Glasberg & Moore (1990) 心理声学 ERB 子带精确频点划分全表（`erb_bandsplit.py`）

由 $\mathrm{ERB}_N(f) = 21.4 \log_{10}(1 + 0.00437 f)$ 在 $[0, 8000\text{ Hz}]$ 等距采样并施加单调 $\ge 1$-bin 投影递推（`build_erb_band_widths`），两套主力模型的精确子带频点宽度数组 $b_k$ 与频率覆盖范围如下：

### 2.1 离线版 `AVRoGridNetLarge`：`48` 子带划分（$N_{\text{fft}} = 512, \Delta f = 31.25\text{ Hz}, \sum_{k=0}^{47} b_k = 257$）

- **精确频宽序列 `b_k`（长度 48）**：
  `[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 2, 4, 3, 4, 4, 4, 4, 5, 6, 5, 7, 6, 7, 8, 9, 9, 9, 11, 11, 12, 13, 14, 15, 16, 18, 20]`
- **分段物理特征**：
  - 子带 `0..14`（共 **15 个 `1-bin` 窄带**，频点 `[0, 15)`，覆盖 `0.00 ~ 468.75 Hz`）：保持 `31.25 Hz` 原生单频点分辨率，无损分辨同性别重叠说话人基频 $F_0$ 与前 3 次谐波；
  - 子带 `15..28`（共 14 个子带，频点 `[15, 58)`，带宽 `2~4 bins`，覆盖 `468.75 ~ 1812.50 Hz`）：覆盖第一、第二共振峰核心母音区；
  - 子带 `29..47`（共 19 个子带，频点 `[58, 257)`，带宽从 `5 bins` 平滑增至 `20 bins`，覆盖 `1812.50 ~ 8000.00 Hz`）：匹配高频清擦音临界频带包络，消除高频随机相位过拟合。

### 2.2 流式版 `CausalAVSubbandStreamNet`：`36` 子带划分（$N_{\text{fft}} = 320, \Delta f = 50.0\text{ Hz}, \sum_{k=0}^{35} b_k = 161$）

- **精确频宽序列 `b_k`（长度 36）**：
  `[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 5, 4, 6, 5, 7, 7, 7, 9, 9, 11, 12, 12, 14, 17]`
- **分段物理特征**：
  - 子带 `0..13`（共 **14 个 `1-bin` 窄带**，频点 `[0, 14)`，覆盖 `0.00 ~ 700.00 Hz`）：保持 `50.0 Hz` 原生单频点谐波分辨率；
  - 子带 `14..25`（共 12 个子带，频点 `[14, 56)`，带宽 `2~6 bins`，覆盖 `700.00 ~ 2800.00 Hz`）：覆盖中频共振峰；
  - 子带 `26..35`（共 10 个子带，频点 `[56, 161)`，带宽从 `7 bins` 平滑增至 `17 bins`，覆盖 `2800.00 ~ 8000.00 Hz`）：大幅压缩帧内与帧间状态空间。

## 3. 双主力模型端到端逐层张量维度追踪大表（以 `B=2, T_f=100` 即 `4.0 s` 序列为例）

设批大小 $B = 2$，视频帧数 $T_f = 100$（`4.0 s` @ `25 fps`），音频采样点数 $N = 64,000$（`4.0 s` @ `16 kHz`）。

### 3.1 `AVRoGridNetLarge`（`T_stft = 4 * 100 + 1 = 401` 帧，`UnboundedGLUCRMHead` 内部 `hidden_dim = round(sqrt(2)*96) = 136`）

| 步序 | 源码模块 / 属性名 | 输入张量形状 | 输出张量形状 | 核心运算说明 |
| ---: | :--- | :--- | :--- | :--- |
| 1 | 原始输入 `(mixture_audio, target_video)` | — | `(2, 64000)`, `(2, 100, 3, 112, 112)` | `16 kHz` 混合波形与 `25 fps` 对齐全脸 RGB |
| 2 | `split_face_and_avhubert_lip` | `(2, 100, 3, 112, 112)` | 全脸 `(2, 3, 100, 112, 112)` + 唇部 `(2, 1, 100, 88, 88)` + `vis_prior (2, 100)` | GPU 原位切片 `y=[57:112], x=[28:84]` 双线性灰度归一化 |
| 3 | `avhubert` (`24L SUPERB + Rank-8 LoRA`) | `(2, 1, 100, 88, 88)` | `(2, 100, 1024)` -> `lip_adapter` -> `(2, 100, 384)` | 24 层无仿射 LN + Softmax 单纯形加权聚合 |
| 4 | `face_encoder` + `face_adapter` | `(2, 3, 100, 112, 112)` | `face_raw (2, 100, 256)` -> `(2, 100, 384)` | `GroupNorm` 全脸运动学编码与对称卷积适配 |
| 5 | `alpha_gate` + `lip_rel_head` | 唇/脸 `(2, 100, 384)` + `vis_prior` | `v_raw (2, 100, 384)`, `c_vis (2, 100)`, `vis_pvad (2, 100)` | 末层 `+2.0` 偏置输出唇部可靠度 $c_{\text{vis}} \in [0, 1]$ |
| 6 | 可靠度门控与线性插值至 `100 Hz` | `v_gated = c_vis * v_raw` | `vis_25hz (2, 100, 384)` -> `vis_100hz (2, 401, 384)` | `F.interpolate(size=401, mode="linear")` |
| 7 | `torch.stft` (`FP32, N=512, H=160, W=400`) | `(2, 64000)` | `x_in (2, 2, 401, 257)` | `center=True` 反射填充 `256` 点，实虚部堆叠 |
| 8 | `erb_split` (`PsychoacousticERBBandSplit`) | `(2, 2, 401, 257)` | `grid (2, 96, 401, 48)` | 48 个子带各自经 `FeatureRMSNorm(2*b_k) + Linear(2*b_k, 96)` |
| 9 | `early_blocks[0..2]` (`3 × TriPathRoPELocoformer`) | `(2, 96, 401, 48)` + `vis_100hz` | `grid (2, 96, 401, 48)` | 频带 BiGRU+RoPE+SwiGLU -> 时序 SwiGLU+RoPE -> FiLM |
| 10 | `aud_25hz_pool` (`Linear(96, 128) + GELU`) | `grid.mean(-1) (2, 96, 401)` | `aud_desc_25hz (2, 100, 128)` | 频带均值池化并下采样对齐 `25 Hz` 视频栅格 |
| 11 | `prelim_pvad_head` (`Linear(514, 1)`) | `[aud(128); vis(384); vp(1); c_vis(1)]` | `prelim_p (2, 100)` | 第一阶段初筛发声概率供双向记忆建锚 |
| 12 | `speaker_memory.compute_affinity` | `aud_desc (2, 100, 128)`, `prelim_p`, `c_vis` | `mem_cos (2, 100)`, `has_pin (2, 100)` | 两遍余弦校验（`p>=0.65, c_vis>=0.40, cos>=0.35`）读取亲和度 |
| 13 | `multimodal_pvad_head` (`516 -> 128 -> 1`) | 6 路拼接 `(2, 100, 516)` | `pvad_logits (2, 100)`, `pvad_prob (2, 100)` | 融合声纹余弦与锁定标志的最终 `25 Hz` `pVAD` |
| 14 | `speaker_memory` + `mem_to_grid(128->96)` | `aud_desc`, `pvad_prob`, `c_vis` | `mem_bias_100hz (2, 96, 401, 1)` -> 加性注入 `grid` | 将全局验证声纹调制广播注入全部 48 个子带 |
| 15 | `late_blocks[0..2]` (`3 × TriPathRoPELocoformer`) | `(2, 96, 401, 48)` + `vis_100hz` | `grid (2, 96, 401, 48)` | 声纹与视觉双重约束下的精细谐波解耦 |
| 16 | `decoder` (`UnboundedGLUCRMHead`, `hidden=136`) | `(2, 96, 401, 48)` | `crm_ri (2, 2, 401, 257)`, `res_ri (2, 2, 401, 257)` | 每带 `96 -> 136 -> 4*b_k` GLU 解码，实部加 `+0.5` 偏置 |
| 17 | 频谱门控复数乘加与 `FP32 torch.istft` | `x_in`, `crm_ri`, `res_ri`, `pvad_100hz` | `est_audio (2, 64000)` | `(0.15+0.85*p)*CRM*X + p*RES` 逆变换精确还原 `64,000` 点 |

### 3.2 `CausalAVSubbandStreamNet`（批模式 `T_wola = 4 * 100 = 400` 帧 vs 单步流式 `step_40ms` `B=1, T_f=1, T_wola=4` 帧，`decoder hidden=91`）

| 步序 | 源码模块 / 属性名 | 批前向输出形状 (`B=2, T_f=100`) | 单步 `step_40ms` 输出形状 (`B=1, T_f=1`) | 严格因果保证机制 |
| ---: | :--- | :--- | :--- | :--- |
| 1 | 原始输入 `(audio, video)` | `(2, 64000)`, `(2, 100, 3, 112, 112)` | `(1, 640)`, `(1, 1, 3, 112, 112)` | 每次恰好消费 `40.0 ms` 音画同步块 |
| 2 | `CausalDualFaceLipStudent` 空间茎 | `face (2, 100, 128)`, `lip (2, 100, 128)` | `face (1, 1, 128)`, `lip (1, 1, 128)` | 帧独立 2D-ConvNeXt（$k_t = 1$，`GroupNorm`） |
| 3 | 2 层左填充 `_CausalDilatedTCNBlock` + `lip_rel_head` | `v_raw (2, 100, 192)`, `c_vis (2, 100)` | `v_raw (1, 1, 192)` + 更新 `vis_caches` `[(1,192,2), (1,192,4)]` | 右侧 padding 恒为 `0`，单步显式左移缓存 |
| 4 | 可靠度门控与因果 ZOH 上采样 | `vis_100hz (2, 400, 192)` | `vis_100hz (1, 4, 192)` | `repeat_interleave(4, dim=1)`（`0.0 ms` 前瞻） |
| 5 | `CausalWOLASTFT.analyze_*_ri` (`FP32`) | `spec_ri (2, 2, 400, 161)` | `spec_ri (1, 2, 4, 161)` + `next_ana_cache (1, 160)` | `Reshape + Slice + Concat` 无 `Unfold` 50% 重叠切帧 |
| 6 | `erb_split` (`36` 子带，`emb_dim=64`) | `grid (2, 64, 400, 36)` | `grid (1, 64, 4, 36)` | 逐带 `FeatureRMSNorm(2*b_k) + Linear(2*b_k, 64)` |
| 7 | `early_blocks[0..1]` (`2 × CausalSubbandGridBlock`) | `grid (2, 64, 400, 36)` | `grid (1, 64, 4, 36)` + `early_states` | 频内 BiGRU + 单向 `UniGRU(128)` + 左填充 `pad=2` GLU 卷积 |
| 8 | `aud_25hz_proj`（每 4 帧因果分组均值） | `aud_desc (2, 100, 96)` | `aud_desc (1, 1, 96)` | `grid.mean(-1).reshape(B, T_f, 4, 64).mean(2)` |
| 9 | 逐帧先读后写：`query_step_affinity` → `multimodal_pvad_head(292->96->1)` → `forward_step` | `pvad_prob (2, 100)`, `mem_mod (2, 100, 96)` | `pvad_prob (1, 1)`, `mem_mod (1, 1, 96)` + `next_mem_state` | 先读 `m_pinned` 预测 `pVAD`，再对比不可变 `m_init` 更新记忆 |
| 10 | `mem_to_grid(96->64)` + `late_blocks[0..1]` | `grid (2, 64, 400, 36)` | `grid (1, 64, 4, 36)` + `late_states` | 因果 ZOH 广播声纹偏置并更新后 2 层循环/卷积缓存 |
| 11 | `decoder` (`UnboundedGLUCRMHead`, `hidden=91`) | `crm_ri (2, 2, 400, 161)`, `res_ri` | `crm_ri (1, 2, 4, 161)`, `res_ri (1, 2, 4, 161)` | 每带 `64 -> 91 -> 4*b_k`，实部 `+0.5` 偏置 |
| 12 | `CausalWOLASTFT.synthesize_*_ri` (`FP32`) | `est_audio (2, 64000)` | `est_audio_chunk_640 (1, 640)` + `next_syn_cache (1, 160)` | 半正弦二阶完美重构，`10.0 ms` WOLA 重叠延迟 |

## 4. 半正弦因果 WOLA 无 `Unfold` 切帧与 `375,300 Bytes` $O(1)$ 状态内存证明

### 4.1 二阶 Princen–Bradley 完美重构与 ONNX 兼容无 `Unfold` 50% 重叠切帧（`causal_wola_stft.py`）

取窗长 $W = 320$（`20.0 ms`）、跳步 $H = 160$（`10.0 ms`），分析窗与合成窗同取严格正半周期正弦窗 $w[n] = \sin(\pi(n+0.5)/320)$，恒满足 $w^2[n] + w^2[n+160] \equiv 1.0$。为彻底消除 `torch.Tensor.unfold` 在导出 ONNX `opset 17` 时引发的形状推导与符号算子失败，代码利用 $W = 2H$ 将长度为 $(M+1)H$ 的左拼接缓冲 `buf` 直接重塑为 `(B, M+1, H)` 半窗块 `hops`，再拼接相邻半窗：

$$\text{frames} = \mathrm{Concat}\!\big(\text{hops}[:, :-1, :],\; \text{hops}[:, 1:, :]\big)_{\text{dim}=-1} \in \mathbb{R}^{B \times M \times 320}$$

该代数变换仅包含 `Reshape + Slice + Concat` 标准算子，与 `unfold` 输出逐比特一致。

### 4.2 `StreamingState` 15 个状态张量 `375,300 Bytes` 逐字节台账（`B=1, K=36, num_blocks=4`）

| 状态槽位名称 | 张量个数 | 精确张量形状 (`float32`) | 元素标量数 | 精确字节数 (`Bytes`) |
| :--- | ---: | :--- | ---: | ---: |
| `ana_cache`（WOLA 左分析缓存） | `1` | `(1, 160)` | `160` | `640` |
| `syn_cache`（WOLA 重叠相加尾缓存） | `1` | `(1, 160)` | `160` | `640` |
| `vis_caches`（2 层因果扩张 TCN 左缓冲，$d=1,2$） | `2` | `(1, 192, 2)`, `(1, 192, 4)` | `384 + 768 = 1,152` | `4,608` |
| `early_states`（前 2 层：`UniGRU` 隐态 + GLU 卷积左缓冲） | `4` | `2 × [(1, 36, 128), (36, 256, 2)]` | `2 × (4,608 + 18,432) = 46,080` | `184,320` |
| `late_states`（后 2 层：`UniGRU` 隐态 + GLU 卷积左缓冲） | `4` | `2 × [(1, 36, 128), (36, 256, 2)]` | `2 × (4,608 + 18,432) = 46,080` | `184,320` |
| `mem_state`（`mem_init`, `mem_ema`, `mem_has_init`） | `3` | `(1, 96)`, `(1, 96)`, `(1, 1)` | `96 + 96 + 1 = 193` | `772` |
| **总计（`7 + 2 * num_blocks = 15` 个张量）** | **`15`** | — | **`93,825`** | **`375,300 B`**（`366.50 KiB` / 十进制 `375.30 KB`） |

## 5. 多分辨率静音感知联合损失体系（`losses/multires_silence_loss.py`）

全部 7 项损失均在显式 `float32`（`torch.amp.autocast(enabled=False)`）下归约：

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{active-SDR}} + w_{\text{stft}}\mathcal{L}_{\text{MR-STFT}} + w_{\text{over}}\mathcal{L}_{\text{over}} + w_{\text{sil}}\mathcal{L}_{\text{silent}} + w_{\text{pvad}}\mathcal{L}_{\text{pVAD-BCE}} + w_{\text{rel}}\mathcal{L}_{\text{vis-rel-BCE}} + w_{\text{distill}}\mathcal{L}_{\text{distill}}$$

1. **`30 dB` 软上限混合有声 SDR（$\tau = 10^{-3}$）**：$\mathcal{L}_{\text{active-SDR}} = 0.5\,\mathcal{L}_{\text{SI-SDR}}^{\le 30\text{dB}} + 0.5\,\mathcal{L}_{\text{SS-SDR}}^{\le 30\text{dB}}$，既优化相位对齐又锁定跨块单位物理幅度；
2. **`{256, 512, 1024}` 三分辨率幂律压缩复数谱损失（$|S|^{0.3}$）**：覆盖 `16 ms ~ 64 ms` 时频分辨率；
3. **`CF-AVSS` 非对称欠估计惩罚**：$\mathcal{L}_{\text{over}} = \mathrm{mean}(\max(0, |S_y|^{0.3} - |S_{\hat{y}}|^{0.3}))$，保护清辅音与弱起音不被静音项压扁；
4. **`-35 dB` 功率域混合相对软地板静音损失**（$\tau_{\text{floor}} = 10^{-3.5}$ 严格作用在均方功率域）：
   $$\mathcal{L}_{\text{silent}} = 10\log_{10}\!\left(\frac{\|M_s\hat{y}\|_2^2 + 10^{-3.5}\|M_s x_{\text{mix}}\|_2^2 + \epsilon}{10^{-3.5}\|M_s x_{\text{mix}}\|_2^2 + \epsilon}\right)$$
5. **双 `25 Hz` BCE 监督与在线蒸馏项**：`pVAD` BCE、唇部可靠度 $1 - s_{\text{occ}}$ BCE 以及流式学生端 `0.5*(1 - cos) + 0.5*L1(LN)` 在线蒸馏损失。

| 损失超参数键名 | Python 类 `__init__` 默认值 | `configs/{large,streaming}_a800.yaml` 生产值 |
| :--- | ---: | ---: |
| `stft_weight` ($w_{\text{stft}}$) | `0.60` | `0.60` |
| `stft_compress_exp` | `0.30` | `0.30` |
| `over_suppress_weight` ($w_{\text{over}}$) | `0.35` | **`0.45`** |
| `silent_weight` ($w_{\text{sil}}$) | `0.08` | **`0.035`** |
| `pvad_bce_weight` ($w_{\text{pvad}}$) | `0.25` | **`0.65`** |
| `vis_rel_bce_weight` ($w_{\text{rel}}$) | `0.20` | `0.20` |
| `visual.distill_weight` ($w_{\text{distill}}$) | `0.25` (`default.yaml`) | `0.0` (`Large`) / **`0.30`** (`Streaming`) |
