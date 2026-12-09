# 2. `AV-TFGridNetV2` 时频分离主干与 `pVAD` 锚定声纹记忆库

## 2.1 4:1 音画精确整数时钟对齐

- **视频帧率**：`25.0 fps`（每帧严格对应 `40.0 ms = 640 samples @ 16kHz`）。
- **复数 STFT 参数**：`n_fft = 512`（`F = 257` 频点），`win_length = 400`（`25.0 ms` Hann 窗），`hop_length = 160`（**严格 `10.0 ms` 帧移**）。
- 每 1 帧 `25Hz` 视觉特征恰好对应 **4 帧** `100Hz` STFT 声学帧，跨模态对齐无任何非整数漂移。在 `bfloat16` 混合精度训练下，STFT 与 iSTFT 显式固定在 `float32` 执行，彻底规避 cuFFT 半精度相位舍入误差。

## 2.2 全频带 / 子频带双路径 GridNet 与跨模态 FiLM 调制

每个 `_TFGridNetLiteBlock` 依次执行三步正交建模：
1. **帧内全频带双向循环建模（Intra-Frame Spectral BiGRU）**：沿压缩频率轴捕获目标人声基频与各次谐波的同步包络；
2. **跨模态视觉 FiLM 调制**：将 `25Hz` 双流融合视觉特征线性插值至 `100Hz`，生成逐帧仿射缩放与偏置 $(\gamma_t, \beta_t)$ 调制所有子频带；
3. **子频带长时序建模（Sub-Band Temporal BiGRU）**：沿 `15s~60s` 时间轴追踪连续共振峰轨迹。

## 2.3 `pVAD` 锚定声纹记忆冻结机制（`AnchoredSpeakerMemoryBank`）

在包含长静默段（`QS`：目标人闭嘴/点头，旁人高声说话）的真实长视频中，常规自适应说话人提取模型最致命的退化是**声纹记忆漂移（Memory Drift）**：模型在目标人闭嘴期间把干扰说话人的声学特征更新进了目标记忆槽，导致后续直接提取成旁人的声音。

`AnchoredSpeakerMemoryBank` 在模型中段引出并行 `25Hz` 多模态 `pVAD` 概率 $\hat{p}_t = \sigma(z_{\text{pvad}}(t))$，对归一化声学原型 $m_t \in \mathbb{R}^{128}$ 施加硬门控更新：
$$m_t = \begin{cases} \text{Norm}\big(\mu m_{t-1} + (1 - \mu) e_{\text{aud}}(t)\big), & \text{if } \hat{p}_t \ge \tau_{\text{open}} \;(0.65) \\ m_{t-1}, & \text{otherwise (严格冻结)} \end{cases}$$
不仅在单段 `15s~60s` 训练序列内生效，在长视频滑窗 Overlap-Add 推理时，`speaker_memory` 还会跨窗口持久传递，即便目标人沉默数分钟后再次开口，声纹锚点依然稳固锁定目标人。
