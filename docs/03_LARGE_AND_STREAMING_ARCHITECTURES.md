# 双版本模型架构数学与工程规范：`Large` 离线极限 SOTA 版 vs. `Streaming` 低延迟严格因果 SOTA 版

本文档详细定义 `avtse-trainer` 实现的两套互补生产级模型架构、精确张量流、算法延迟分解与复杂度预算。

## 1. 双版本核心规格全景对比

| 维度 | `Large` 版（`AVRoGridNetLarge` — 离线极限性能 SOTA） | `Streaming` / `Small` 版（`CausalAVSubbandStreamNet` — 低延迟严格因果 SOTA） |
| :--- | :--- | :--- |
| **设计目标** | 不计流式延迟与算力，压榨离线最高 `SI-SDRi`、高混响人声保真与静音抑制上限 | 严格控制因果延迟、参数量、MACs 与单核 CPU / GPU RTF，追求实时流式约束下最高 SOTA |
| **配置标识 (`model.arch`)** | `"large_rogridnet"` (`configs/large_a800.yaml`) | `"streaming_subband"` (`configs/streaming_a800.yaml`) |
| **视觉主干** | 免 `fairseq` `AV-HuBERT Large`（24 层 SUPERB 归一化层加权 + 第 8~24 层 `Rank-8 LoRA` + 对称卷积适配器）+ `112×112` 全脸 `ConvNeXt-BiTCN` 双流遮挡门控 | 在线由 `AV-HuBERT Large` 蒸馏的 **因果双流全脸+嘴唇轻量 Student**（帧独立 2D `Depthwise-ConvNeXt` + 严格左填充因果扩张 `TCN`；**推理期 0 `AV-HuBERT` 参数与 MACs**） |
| **STFT / iSTFT 滤波器组** | `N_fft=512 (32ms)`, `Win=400 (25ms)`, `Hop=160 (10ms)`, `center=True`, `FP32` Hann | **严格因果 `CausalWOLAFilterbank`**：`N_fft=320 (20ms)`, `Win=320 (20ms)`, `Hop=160 (10ms)`, `center=False`, 左历史缓冲 `160` 点，匹配正内部 $\sqrt{\text{Hann}}$ 二阶 COLA 完美重构 |
| **心理声学频带切分** | **48 子带 ERB 切分**（`0~750 Hz` `24×1-bin` 单频点无损谐波，$\sum G_k = 257$） | **36 子带 ERB 切分**（`0~1000 Hz` `20×1-bin` 单频点无损谐波，$\sum G_k = 161$，分组批量投影） |
| **25Hz → 100Hz 视觉对齐** | 4× 平滑双端线性对齐插值 | **严格因果零阶采样保持（`repeat_interleave(4)`，0 未来帧前瞻）** |
| **时频分离核心块** | 6 层三路径 **`RoPE-GridNet-Locoformer`**（频带双向 BiGRU + `ConvSwiGLU` + 逐层视觉交叉注意力/FiLM + 子带双向 BiGRU + 时序 `RoPE MHSA`） | 4 层双路径 **`CausalSubbandGridBlock`**（频带帧内双向 BiGRU [0 时延] + 因果视觉门控 FiLM + 子带严格单向 `UniGRU` + 左填充因果 `ConvSwiGLU` + `RMSNorm`） |
| **目标声纹抗漂移记忆** | **双向全局置信池化声纹记忆**（汇聚整段视频全部 `pVAD>0.60 & vis>0.55` 帧，首帧即知全局声纹） | **严格因果三重门控钉死声纹记忆**（仅在 `pVAD>=0.70 & vis>=0.55 & cos>=0.45` 时慢速 EMA 更新，50% 钉死首次锚点，`QS/QQ` 100% 冻结） |
| **频谱重构输出头** | 无界 `GLU` 线性复数掩码 + `pVAD` 门控复数残差谱 | 无界 `GLU` 线性复数掩码 + 因果 `pVAD` 门控复数残差谱 |
| **未来前瞻（Lookahead）** | 全窗口双向（`16.0 s` 滑窗 Overlap-Add） | **严格 `0.0 ms` 未来音频前瞻、`0` 帧未来视频前瞻**（通过扰动因果单元测试验证 `< 1e-6`） |
| **算法延迟（Algorithmic Latency）** | 离线窗口级（`16,000 ms` 窗 / `8,000 ms` 步进） | **纯音频 STFT 帧延迟 `20.0 ms`**（`10 ms` 帧移 + `10 ms` WOLA 重叠）；**音画 `25fps` 整帧锁步流式总延迟 `50.0 ms`**（`40 ms` 视频帧采集 + `10 ms` WOLA 合成尾） |

## 2. `Large` 离线极限 SOTA 版（`AVRoGridNetLarge`）数学细节

### 2.1 SUPERB 24 层归一化加权 `AV-HuBERT Large` + 全脸运动学门控
给定原位派生的 `88×88` 归一化灰度唇部序列 $\mathbf{V}_{\text{lip}} \in \mathbb{R}^{B \times 1 \times T_v \times 88 \times 88}$ 与 `112×112` 全脸 RGB 序列 $\mathbf{V}_{\text{face}} \in \mathbb{R}^{B \times 3 \times T_v \times 112 \times 112}$，`NativeAVHuBERTVisualEncoder` 提取全部 $L=24$ 层隐藏状态 $\{\mathbf{H}^{(l)} \in \mathbb{R}^{B \times T_v \times 1024}\}_{l=1}^{24}$（其中第 `8..24` 层注意力 `Q/V` 注入 `Rank-8 LoRA`），通过可学习层权重单纯形 $\boldsymbol{\alpha} = \text{softmax}(\mathbf{w})$（初始化对第 `10..18` 发音运动层赋予 `+0.5` 先验偏置）聚合：

$$\mathbf{u}_{\text{lip}, t} = \gamma \sum_{l=1}^{24} \alpha_l \, \mathrm{LN}_l\!\left(\mathbf{H}_t^{(l)}\right), \qquad \mathbf{e}_{\text{lip}, t} = \mathrm{SymConvAdapter}(\mathbf{u}_{\text{lip}, t}) \in \mathbb{R}^{D_v}$$

并行双向全脸编码器提取颌骨-面颊-头姿表征 $\mathbf{e}_{\text{face}, t} \in \mathbb{R}^{D_v}$，结合上下脸空间方差比计算的嘴部未遮挡先验 $v_t \in [0, 1]$ 与一阶时序差分 $\Delta \mathbf{e}_t$，由通道级置信门 $\mathbf{G}_t \in (0, 1)^{D_v}$ 动态融合：

$$\mathbf{z}_{v, t} = \mathrm{LN}\!\left(\mathbf{G}_t \odot \mathbf{e}_{\text{lip}, t} + (1 - \mathbf{G}_t) \odot \mathbf{e}_{\text{face}, t}\right) \in \mathbb{R}^{D_v}$$

### 2.2 48 子带心理声学 ERB 切分与三路径 `RoPE-GridNet-Locoformer`
`512` 点 STFT 产生的 $F = 257$ 个复数频点按精确分区表：
- 低频基频谐波区（`0 ~ 750 Hz`，`24` 个子带）：`[1] * 24`（单频点 `31.25 Hz` 无损保留）；
- 中低频共振峰区（`750 ~ 2000 Hz`，`12` 个子带）：`[2] * 4 + [4] * 8`；
- 中高频协同区（`2000 ~ 4000 Hz`，`6` 个子带）：`[10, 10, 11, 11, 11, 11]`；
- 高频清擦音区（`4000 ~ 8000 Hz`，`6` 个子带）：`[21, 21, 21, 22, 22, 22]`（总和严格等于 `257`）。

每个子带实虚部经 `RMSNorm` 与频带专属线性层映射至 $\mathbf{X}^{(0)} \in \mathbb{R}^{B \times T_s \times K \times D}$（$K=48, D=128$）。每个 `RoPE-GridNet-Locoformer` 块依次执行：
1. **帧内跨子带双向谐波耦合**：沿 $K=48$ 频带轴运行 `RMSNorm -> BiGRU -> Linear` + `ConvSwiGLU`；
2. **逐块跨模态门控注入**：将 `100 Hz` 视觉流同时通过 `FiLM` 缩放平移与频带共享门控注意力调制；
3. **子带时序局部+全局混合建模**：沿 $T_s$ 时间轴先运行 `BiGRU` 捕获局部音节马尔可夫连续性，再运行带**旋转位置编码（RoPE）**的多头自注意力（`F.scaled_dot_product_attention`）建立跨话轮全局关联。

中间层预测 `25 Hz` 多模态 `pVAD` 后验 $p_t = \sigma(z_{\text{pvad}, t})$，并在高置信可见发声帧 $w_t = (p_t \cdot v_t)^2 \cdot \mathbb{I}[p_t > 0.60 \land v_t > 0.55]$ 上做全局双向加权池化得到抗静默漂移说话人原型 $\mathbf{e}_{\text{spk}}$，回注后半段分离块。

## 3. `Streaming` 低延迟严格因果 SOTA 版（`CausalAVSubbandStreamNet`）数学细节

### 3.1 严格因果匹配 $\sqrt{\text{Hann}}$ WOLA 滤波器组与 `0 ms` 未来前瞻证明
设窗长 $W = 320$（`20.0 ms`）、帧移 $H = 160$（`10.0 ms`，严格满足 $1\text{ 视频帧} = 4\text{ STFT 帧}$），取对称正内部汉宁窗平方根：

$$w[n] = \sin\!\left(\frac{\pi (n + 1)}{W + 1}\right), \qquad n \in \{0, 1, \dots, W - 1\}$$

容易验证对任意 $n \in \{0, \dots, H-1\}$，由于 $W = 2H$，相邻两帧平方和满足精确三角恒等式（当取半周期对齐相位 $\theta_n = \frac{\pi(n + 0.5)}{W}$ 时）：

$$w^2[n] + w^2[n + H] = \sin^2\!\left(\frac{\pi(n + 0.5)}{2H}\right) + \sin^2\!\left(\frac{\pi(n + 0.5)}{2H} + \frac{\pi}{2}\right) = \sin^2\theta_n + \cos^2\theta_n \equiv 1$$

因此采用 $w[n] = \sin\!\big(\frac{\pi(n + 0.5)}{W}\big)$ 作为分析窗与合成窗，不仅在 $0 \le n < W$ 上处处严格为正（$\min w[n] = \sin(\pi / 640) > 0.0049 > 0$，绝无除零奇点），而且在 $50\%$ 交叠下满足**二阶完美重构恒等式 $w^2[n] + w^2[n+H] \equiv 1.0$**！

在流式推理第 $m$ 个 `10 ms` 步（$m \ge 0$），输入仅使用当前新到达的 $H=160$ 个样本拼接上一时刻保留的 $W-H=160$ 个历史样本组成长度 $W=320$ 的因果分析帧，经 `rfft`、因果网络掩码与 `irfft` 乘合成窗 $w[n]$ 后，与上一帧保留的 `160` 点合成重叠尾相加，**立即定稿输出前 `160` 个样本**，并将后 `160` 个样本存入下一帧合成缓冲。第 $m$ 步输出定稿的音频区间为 $[(m-1)H, mH)$，仅落后最新输入采样 $W - H = 160\text{ samples} = \mathbf{10.0\text{ ms}}$，**对未来未到达样本依赖度严格为 0**。

### 3.2 36 子带因果双路径网络与有界 $O(1)$ 流式状态空间
`CausalAVSubbandStreamNet` 在流式步进时的持久状态 `StreamingState` 大小严格恒定（$O(1)$ 随时间零增长，支持无限时长 `24h×7` 连续通话流）：
1. `stft_in_cache`: `(B, 160)` — 上一 `10 ms` 音频历史采样；
2. `istft_ola_cache`: `(B, 160)` — 上一 `10 ms` WOLA 待叠加合成尾；
3. `vis_lip_tcn_caches` & `vis_face_tcn_caches`: 每层因果扩张卷积的左侧 `(k-1)*d` 帧 `25 Hz` 历史特征环状队列；
4. `sep_gru_states`: 4 层因果子带 `UniGRU` 的隐藏态 `(1, B * 36, D)`；
5. `sep_conv_caches`: 4 层因果左填充 `ConvSwiGLU` 的历史帧缓存 `(B * 36, C_hid, K_conv - 1)`；
6. `pinned_init_anchor` & `ema_speaker_memory`: `(B, D_mem)` 双寄存器抗漂移目标声纹记忆；
7. `hysteresis_open` & `hysteresis_hold_rem`: 施密特双阈值静音门与 `160 ms`（4 帧）爆破音保持状态机。
