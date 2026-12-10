# 双版本模型架构数学与工程规范：`AVRoGridNetLarge`（离线极限 SOTA 版）vs. `CausalAVSubbandStreamNet`（低延迟严格因果 SOTA 版）

本文档与 `src/avtse_trainer/` 生产代码逐参数严格对齐，定义两套互补模型架构、精确张量流、心理声学 ERB 子带划分、`StreamingState` 逐字节内存台账、因果 WOLA 零延迟证明及多分辨率静音感知损失公式。

## 1. 双版本核心规格全景对比（与 `configs/large_a800.yaml` & `configs/streaming_a800.yaml` 100% 对齐）

| 维度 | `Large` 版（`AVRoGridNetLarge` — 离线极限性能 SOTA） | `Streaming` 版（`CausalAVSubbandStreamNet` — 低延迟严格因果 SOTA） |
| :--- | :--- | :--- |
| **注册表标识 (`model.arch`)** | `"av_rogridnet_large"` (`configs/large_a800.yaml`) | `"causal_av_subband_stream"` (`configs/streaming_a800.yaml`) |
| **视觉主干 (`visual.mode`)** | `"dual_avhubert_face"`：免 `fairseq` `AV-HuBERT Large`（24 层 SUPERB 归一化层加权 + 全 24 层 `q_proj/v_proj` `Rank-8 LoRA` + 对称卷积适配器）+ `112×112` 全脸 `LightweightFullFaceKinematicsEncoder`（前端内部 `face_dim = 256`，向 `AVRoGridNetLarge` 输出 `fused_vis_dim = 384` + `lip_rel_head` $c_{\text{vis}}$） | `"causal_dual_student"`（`CausalDualFaceLipStudent`）：帧独立 2D `Depthwise-ConvNeXt`（全脸 `112×112` + 嘴唇 `88×88`）+ 2 层左填充 `_CausalDilatedTCNBlock`（$k=3, d \in \{1, 2\}$）+ `lip_rel_head`（`fused_vis_dim = 192, face_dim = 128`；训练期由冻结 `AV-HuBERT Large` 在线蒸馏，**部署期 0 Teacher 参数**） |
| **STFT / iSTFT 滤波器组** | `N_fft=512 (32 ms)`, `win=400 (25 ms)`, `hop=160 (10 ms)`, `center=True`, `FP32` Hann（ONNX 导出切换为纯实数 `RealCenteredSTFT512`） | **严格因果 `CausalWOLASTFT`**：`N_fft=320 (20 ms)`, `win=320 (20 ms)`, `hop=160 (10 ms)`, `center=False`, 左历史缓存 `160` 点，半正弦窗 $w[n]=\sin(\pi(n+0.5)/320)$ 二阶完美重构（ONNX 导出切换为 `RealDFTMatrix`） |
| **心理声学 ERB 频带切分** | `build_erb_band_widths(512, 16000, 48)`（$F=257 \to K=48$，嵌入维 `emb_dim = 96`，最低 `15` 带为 `1-bin`） | `build_erb_band_widths(320, 16000, 36)`（$F=161 \to K=36$，嵌入维 `emb_dim = 64`，最低 `14` 带为 `1-bin`） |
| **`25 Hz → 100 Hz` 视觉对齐** | 双端线性插值 `F.interpolate(..., size=T_stft, mode="linear")` | **严格因果零阶保持 `repeat_interleave(4, dim=1)`（`0.0 ms` 未来视频泄漏）** |
| **时频分离核心块** | `num_blocks = 6`（前 3 + 后 3）`TriPathRoPELocoformerBlock`（`emb_dim = 96, hidden_dim = 192, attn_heads = 4`：频带 BiGRU + 1D-RoPE MHSA + ConvSwiGLU、时序 Macaron ConvSwiGLU + 1D-RoPE MHSA、$c_{\text{vis}}$ 门控视觉 FiLM） | `num_blocks = 4`（前 2 + 后 2）`CausalSubbandGridBlock`（`emb_dim = 64, hidden_dim = 128, ffn_hidden = 128`：频带帧内双向 BiGRU [0 时延] + 时序单向 `UniGRU` + 左填充 `pad_left=2` 256 通道 GLU `ffn_dw` + $c_{\text{vis}}$ 门控视觉 FiLM） |
| **目标声纹抗漂移记忆与 25 Hz `pVAD` 维度链** | `aud_25hz_pool: Linear(96, 128)` -> `prelim_pvad_head: Linear(128+384+2, 1)` (`514 -> 1`) -> `BidirectionalVerifiedSpeakerMemory(128, open_pvad=0.65, min_vis=0.40, min_cos=0.35)` -> `compute_affinity` -> `multimodal_pvad_head: Linear(128+384+4, 128) -> GELU -> Linear(128, 1)` (`516 -> 128 -> 1`) | `aud_25hz_proj: Linear(64, 96)` -> `query_step_affinity`（先读后写）-> `multimodal_pvad_head: Linear(96+192+4, 96) -> GELU -> Linear(96, 1)` (`292 -> 96 -> 1`) -> `CausalPinnedSpeakerMemory(96, momentum=0.94, open_pvad=0.65, min_vis=0.40, min_cos=0.30)` |
| **频谱重构输出头** | `UnboundedGLUCRMHead`：$\hat{S} = (0.15 + 0.85 p_{100\text{Hz}})((0.5 + M_r) + j M_i) X + p_{100\text{Hz}}(R_r + j R_i)$ | `UnboundedGLUCRMHead`：$\hat{S} = (0.15 + 0.85 p_{100\text{Hz}})((0.5 + M_r) + j M_i) X + p_{100\text{Hz}}(R_r + j R_i)$ |
| **算法延迟与长音频推理** | YAML 运行时配置 `window_sec = 12.0 s` / `hop_sec = 6.0 s` 半汉宁 OLA（有效块延迟 `12,000 ms`；注：`large_rogridnet.py` 中 `latency_report()` 默认静态报告 `bimodal_chunk_latency_ms = 16000.0` 基准块） | **`10.0 ms` WOLA 合成延迟 / `20.0 ms` 音频分析窗 / `50.0 ms` `25 fps` 音画锁步总算法延迟**（支持无限长 `step_40ms()` 状态递推） |

## 2. 心理声学 Glasberg & Moore (1990) ERB 频带切分器（`erb_bandsplit.py`）

`PsychoacousticERBBandSplit` 直接基于 Glasberg & Moore (1990) 等效矩形带宽标度自动构造严格单调非空频带分区：

$$\mathrm{ERB}_N(f) = 21.4 \log_{10}(1 + 0.00437 f), \qquad f(\mathrm{ERB}_N) = \frac{10^{\mathrm{ERB}_N / 21.4} - 1}{0.00437}$$

在 $[0, f_s / 2]$（`0 ~ 8000 Hz`）上等距采样 $K+1$ 个 ERB 边界并量化至离散 FFT 频点后，经前向-后向单调投影保证每一子带宽度 $b_k \ge 1$ 且 $\sum_{k=1}^{K} b_k = F$：
- `Large`（$N_{\text{fft}}=512, F=257, K=48$）：最低 `15` 个子带（`0 ~ 468.75 Hz`）保持 `1-bin`（`31.25 Hz`）单频点分辨率以分离同性别交错谐波，高频清擦音区平滑拓宽；
- `Streaming`（$N_{\text{fft}}=320, F=161, K=36$）：最低 `14` 个子带（`0 ~ 700 Hz`）保持 `1-bin`（`50.0 Hz`）单频点分辨率，高频按 ERB 对数压缩；
- 每个子带实虚部拼接为 `2 * b_k` 维向量，经 `nn.ModuleList` 中的无偏置 **`FeatureRMSNorm(2 * b_k)`**（保留子带间相对能量比线索）与专属 `nn.Linear(2 * b_k, C)` 映射为统一维度 $C$，输出四维张量 $\mathbf{G}^{(0)} \in \mathbb{R}^{B \times C \times T_{\text{stft}} \times K}$。

## 3. 恒等中心化无界 GLU 复数比值掩码与 `0.15` 有声下限（`UnboundedGLUCRMHead`）

针对每个子带 $k$，`UnboundedGLUCRMHead` 输出 `4 * b_k` 个门控线性单元值（掩码实虚部与残差实虚部），并对掩码实部施加 **`+0.5` 恒等透传偏置**：

$$M_r(t, f) = 0.5 + u_{0}(t, f)\,\sigma(g_{0}(t, f)), \qquad M_i(t, f) = u_{1}(t, f)\,\sigma(g_{1}(t, f))$$

$$R_r(t, f) = u_{2}(t, f)\,\sigma(g_{2}(t, f)), \qquad R_i(t, f) = u_{3}(t, f)\,\sigma(g_{3}(t, f))$$

结合 `100 Hz` 多模态发声概率 $\hat{p}_{100\text{Hz}}(t) \in (0, 1)$，目标复数谱实虚部由纯实数复数乘法重构（全程无 `torch.complex` 依赖，天然兼容 ONNX 导出）：

$$\widetilde{M}_{r,i}(t, f) = \big(0.15 + 0.85\,\hat{p}_{100\text{Hz}}(t)\big) M_{r,i}(t, f), \qquad \widetilde{R}_{r,i}(t, f) = \hat{p}_{100\text{Hz}}(t)\, R_{r,i}(t, f)$$

$$\widehat{S}_r = X_r \widetilde{M}_r - X_i \widetilde{M}_i + \widetilde{R}_r, \qquad \widehat{S}_i = X_r \widetilde{M}_i + X_i \widetilde{M}_r + \widetilde{R}_i$$

## 4. `Streaming` 严格因果半正弦 WOLA 完美重构与 `375,300 Bytes` $O(1)$ 状态空间证明

取窗长 $W = 320$（`20.0 ms`）、帧移 $H = 160$（`10.0 ms`，$W = 2H$），定义分析窗与合成窗同为严格正内部半正弦窗：

$$w[n] = \sin\!\left(\frac{\pi (n + 0.5)}{320}\right) > 0, \qquad n \in \{0, 1, \dots, 319\}$$

对任意帧内采样位置 $n \in \{0, \dots, 159\}$，相邻两帧重叠平方和恒满足：

$$w^2[n] + w^2[n + 160] = \sin^2\!\left(\frac{\pi(n + 0.5)}{320}\right) + \sin^2\!\left(\frac{\pi(n + 0.5)}{320} + \frac{\pi}{2}\right) = \sin^2\theta_n + \cos^2\theta_n \equiv 1.0$$

故无需任何除法包络归一化即可在 `10.0 ms` 重叠延迟下达到机器精度完美重构。每次 `step_40ms(audio_b640, video_b1chw, state)` 执行 4 个 `10 ms` WOLA 子步与 1 个 `40 ms` 视频步，`StreamingState` 的 15 个 `float32` 状态张量（`B=1, K=36`）精确字节台账如下（其中 `ffn_hidden = 2 * emb_dim = 128`，GLU 深度卷积 `ffn_dw` 门控翻倍至 `2 * ffn_hidden = 256` 通道且 `pad_left = 2`）：

| 状态字段 | 张量数 | 精确形状 (`B=1, K=36`) | `float32` 标量数 | 精确字节数 (`Bytes`) |
| :--- | ---: | :--- | ---: | ---: |
| `ana_cache` | `1` | `(1, 160)` | `160` | `640` |
| `syn_cache` | `1` | `(1, 160)` | `160` | `640` |
| `vis_caches` | `2` | `(1, 192, 2)`, `(1, 192, 4)` | `384 + 768 = 1,152` | `4,608` |
| `early_states` (2 层) | `4` | `2 × [(1, 36, 128), (36, 256, 2)]` | `2 × (4,608 + 18,432) = 46,080` | `184,320` |
| `late_states` (2 层) | `4` | `2 × [(1, 36, 128), (36, 256, 2)]` | `2 × (4,608 + 18,432) = 46,080` | `184,320` |
| `mem_state` (`init/ema/flag`) | `3` | `(1, 96)`, `(1, 96)`, `(1, 1)` | `96 + 96 + 1 = 193` | `772` |
| **合计 (`Total`)** | **`15`** | — | **`93,825`** | **`375,300 B`** (`366.50 KiB / 0.358 MiB`，十进制 `375.30 KB / 0.375 MB`) |

状态总内存恒定为 **`375,300 Bytes`（`366.50 KiB`）**，随通话时长 $T \to \infty$ 严格 $O(1)$ 零增长。

## 5. 多分辨率静音感知与唇部可靠度联合损失（`MultiResSilenceAwareAVTSELoss`）

所有损失项在显式 `float32`（`torch.amp.autocast(enabled=False)`）下计算，总目标函数为：

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{active-SDR}} + w_{\text{stft}}\mathcal{L}_{\text{MR-STFT}} + w_{\text{over}}\mathcal{L}_{\text{over}} + w_{\text{sil}}\mathcal{L}_{\text{silent}} + w_{\text{pvad}}\mathcal{L}_{\text{pVAD-BCE}} + w_{\text{rel}}\mathcal{L}_{\text{vis-rel-BCE}} + w_{\text{distill}}\mathcal{L}_{\text{distill}}$$

1. **`30 dB` 软截断混合 `0.5 * SI-SDR + 0.5 * SS-SDR`（$\tau = 10^{-3}$）**：仅在有声帧掩码 $M_a$ 非空样本上计算，锁定跨块单位物理增益并防止高信噪比简单样本主导梯度；
2. **`{256, 512, 1024}` 三分辨率幂律压缩复数谱损失（$|S|^{0.3}$）**：同时约束 `16 ms` 塞音瞬态与 `64 ms` 基频谐波相位；
3. **`CF-AVSS` 非对称欠估计保护项**：$\mathcal{L}_{\text{over}} = \mathrm{mean}(\max(0, |S_y|^{0.3} - |S_{\hat{y}}|^{0.3}))$，防止静音惩罚吞噬弱清辅音；
4. **`-35 dB` 功率域混合相对软地板静音损失**（注意 $\tau_{\text{power}} = 10^{-35/10} = 10^{-3.5} \approx 3.1623 \times 10^{-4}$ 严格定义在**均方能量/功率域**上，而非线性幅度域）：
   $$\mathcal{L}_{\text{silent}} = 10\log_{10}\!\left(\frac{\|M_s\hat{y}\|_2^2 + 10^{-3.5}\|M_s x_{\text{mix}}\|_2^2 + \epsilon}{10^{-3.5}\|M_s x_{\text{mix}}\|_2^2 + \epsilon}\right)$$
5. **Python 类默认权重 vs. 生产 YAML 配置覆盖对照表**：

| 损失超参数 | `MultiResSilenceAwareAVTSELoss.__init__` 默认值 | `configs/{large,streaming}_a800.yaml` 生产覆盖值 |
| :--- | ---: | ---: |
| `stft_weight` ($w_{\text{stft}}$) | `0.60` | `0.60` |
| `stft_compress_exp` | `0.30` | `0.30` |
| `over_suppress_weight` ($w_{\text{over}}$) | `0.35` | **`0.45`** |
| `silent_weight` ($w_{\text{sil}}$) | `0.08` | **`0.035`** |
| `pvad_bce_weight` ($w_{\text{pvad}}$) | `0.25` | **`0.65`** |
| `vis_rel_bce_weight` ($w_{\text{rel}}$) | `0.20` | `0.20` |
