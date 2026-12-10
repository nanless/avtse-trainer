> **文档导航**：[返回仓库主文档 (`../README.md`)](../README.md) · [01. 2022–2026 前沿文献调研与架构映射](01_SOTA_SURVEY_2022_2026.md) · [02. 五轮架构批判性反思与缺陷根治台账](02_FOUR_ROUND_CRITICAL_REFLECTION.md) · [上一篇：03. 双版本架构数学推导与张量规范](03_LARGE_AND_STREAMING_ARCHITECTURES.md) · **当前：04. 锁定后唇部遮挡降级与纯实数 ONNX 部署** · [下一篇：05. 双卡基准评测与选模法医审计](05_BENCHMARK_AND_COMPOSITE_AUDIT.md)

# 04. 目标锁定后唇部遮挡优雅降级、`3×3` 分段保持率评测与纯实数 `opset 17` ONNX 部署规范

本白皮书与 `src/avtse_trainer/models/{speaker_memory.py,visual_frontend.py,causal_visual_student.py,causal_wola_stft.py,streaming_subband.py,large_rogridnet.py}` 及 `src/avtse_trainer/engine/{onnx_export.py,profiler_and_eval.py,inference.py}` 生产源码逐行对齐，详述目标锁定后唇部遮挡优雅降级机制、反事实配对 `3×3` 分段保持率评测协议，以及零 `Complex64` 张量、零 `DFT/STFT` 算子、零 `Unfold` 算子的纯实数 `opset 17` ONNX 三模式部署规范。

## 1. 目标锁定后唇部遮挡五阶段状态转换全景

在真实会议、手持麦克风演讲与视频通话中，模型在起始 `1.5~2.5 s` 锁定目标说话人后，常遭遇**完全遮挡（`full_occlusion`，上半脸眼部 `[0:50%H]` 仍可见，全帧非黑屏）**、**半平面遮挡（`half_occlusion`）**与**大幅偏航转身（`turn_away`）**。`avtse-trainer` 通过因果唇部可靠度 $c_{\text{vis}}(t)$、不可变初值锚点 $\mathbf{m}_{\text{init}}$ 写入锁与复合锚点 $\mathbf{m}_{\text{pinned}}$ 亲和度接管，实现无损主权移交：

```mermaid
flowchart TD
    S0["阶段 0: 目标锁定前 (冷启动期, has_init = False)<br/>m_init = 0, m_ema = 0, s_mem(t) = 0<br/>依赖音唇同步特征等待目标首次可见发声"]
    S1["阶段 1: 可见发声锁定期 (t < t_lock, 清晰音唇同步)<br/>准入条件: pVAD(t) >= 0.65 且 c_vis(t) >= 0.40<br/>首次命中锁定不可变 m_init; 后续满足 cos(e_t, m_init) >= 0.30 时更新 m_ema (动量 0.94)"]
    S2["阶段 2: 锁定后长时唇部遮挡期 (c_vis(t) < 0.40 且目标持续发声)<br/>1. 记忆硬冻结: g_write = 0, m_init 与 m_ema 100% 锁定遮挡前状态<br/>2. FiLM 恒等退化: v_gated(t) = c_vis(t) * v_raw(t) -> 0, 阻断假闭嘴抑制<br/>3. 声纹接管 pVAD: 读取复合锚点 m_pinned = Norm(0.5*m_init + 0.5*m_ema), 高 s_mem 维持连续提取"]
    S3["阶段 3: 遮挡期间旁人插话拒斥 (c_vis(t) < 0.40 且目标停顿, 干扰人高能发声)<br/>1. 记忆双重防毒化: c_vis < 0.40 且 cos(e_int, m_init) < 0.30, 零声纹漂移<br/>2. 亲和度骤降: s_mem(t) = cos(e_int, m_pinned) 跌落, multimodal_pvad_head 输出 pVAD < 0.14<br/>3. 迟滞静音钳位: 外层施密特门度过 6 帧 (240 ms) 保持期后将旁人漏音硬钳位至 0"]
    S4["阶段 4: 遮挡解除与双模态协同恢复 (c_vis(t) >= 0.40)<br/>lip_rel_head 检测唇动恢复, 视觉 FiLM 平滑重激活<br/>校验 cos(e_t, m_init) >= 0.30 通过后恢复 m_ema 稳态跟踪"]

    S0 -->|"首次满足 pVAD >= 0.65 且 c_vis >= 0.40"| S1
    S1 -->|"持续满足 c_vis >= 0.40 且 cos(e_t, m_init) >= 0.30"| S1
    S1 -->|"手掌/麦克风遮挡或转身致 c_vis(t) < 0.40 (目标继续说话)"| S2
    S2 -->|"跨 >5 s 长时遮挡, cos(e_t, m_pinned) 持续高值"| S2
    S2 -->|"遮挡未解除, 目标停顿且旁人开口 (s_mem 骤降)"| S3
    S3 -->|"目标重新开口 (cos(e_t, m_pinned) 回升驱动 pVAD >= 0.30)"| S2
    S2 -->|"手掌移开或转回正面, c_vis(t) >= 0.40"| S4
    S3 -->|"遮挡解除且目标重新可见发声, c_vis(t) >= 0.40"| S4
    S4 -->|"回归正常双模态锁定跟踪"| S1
```

## 2. 唇部遮挡优雅降级核心组件源码级规范

1. **因果 `lip_rel_head` 与 `+2.0` 偏置初始化**：
   `lip_rel_head` 定义为 `Linear(fused_dim + 1, 64) -> GELU -> Linear(64, 1)`，末层偏置显式初始化为 **`+2.0`**（第 0 步初始可靠度 $\sigma(+2.0) \approx 0.8808 > 0.40$，防止冷启动死锁），预测 $c_{\text{vis}}(t) = P_{\text{frame}}(t) \cdot \sigma(z_{\text{rel}}(t))$，并以 $1 - \text{occlusion\_severity}_{25\text{Hz}}(t)$ 施加 BCE 监督（`vis_rel_bce_weight = 0.20`）。注意两套前端的单模态视觉 `pVAD` 输入差异：`CausalDualFaceLipStudent.pvad_head` 输入 `cat([fused, c_vis], -1)`（`193` 维），而 `DualStreamVisualFrontend.visual_pvad_head` 输入 `cat([fused, face_raw], -1)`（`640` 维）。
2. **训练期锁定后特征级诱饵掩码（`apply_training_post_lock_visual_mask`）**：
   当帧长 `T >= 40` 时以 `mask_prob = 0.30` 触发，保留锁定期 $t_{\text{lock}} \in [20, \min(60, \lfloor T/2 \rfloor))$，对后续区间按 `50%` 全特征置零或 `50%` 替换为 `.detach()` 隔离梯度的锁定期单帧静态诱饵（配 $c_{\text{vis}} \sim \mathcal{U}(0, 0.10)$）。
3. **非对称抗漂移声纹记忆（`CausalPinnedSpeakerMemory`）**：
   - **写入门严格对比不可变初值锚点 $\mathbf{m}_{\text{init}}$**：$g_{\text{write}}(t) = \mathbb{I}[\hat{p}(t) \ge 0.65 \land c_{\text{vis}}(t) \ge 0.40 \land (\neg\mathrm{has\_init} \lor \langle \mathbf{e}_t, \mathbf{m}_{\text{init}} \rangle \ge 0.30)]$。任何遮挡帧（$c_{\text{vis}} < 0.40$）写入门恒为 `0`，且永久不可变的 $\mathbf{m}_{\text{init}}$ 彻底阻断准入锥渐进漂移（Threshold Creep）；
   - **读取端对比 `50/50` 复合锚点 $\mathbf{m}_{\text{pinned}}$**：$\mathbf{m}_{\text{pinned}} = \mathrm{Norm}(0.5\,\mathbf{m}_{\text{init}} + 0.5\,\mathbf{m}_{\text{ema}})$，计算余弦亲和度 $s_{\text{mem}}(t)$ 连同锁定标志送入 6 路拼接 `multimodal_pvad_head`；
   - **推理外层施密特迟滞静音门（`apply_causal_hysteresis_hold`）**：生产运行参数 `open_thresh = 0.30`、`close_thresh = 0.14`、`min_hold_frames = 6`（`240 ms` 爆破音与瞬态保持窗）。

## 3. `evaluate_post_lock_occlusion_matrix` 反事实配对 `3×3` 评测协议

- **样本准入过滤**：固定前 `lock_duration_sec = 2.0 s`（`lock_f = 50` 帧）可见锁定窗，仅纳入有效帧 `n_f > 65`（`> 2.60 s`）且前 `50` 帧目标活跃帧 `sum(gt_p[:50]) >= 10`（`>= 0.40 s`）的样本；
- **3 个锁定后持续时间桶**：`0_2s`（帧 `[50, 100)`）、`2_5s`（帧 `[100, 175)`）、`gt_5s`（帧 `[175, n_f)`），且每桶内目标真值活跃帧 `sum(bk_frames) >= 8` 方才计入统计；
- **3 种确定性空间遮挡模式**（自第 `50` 帧起注入）：`full_occlusion`（保留上半脸 `[0:50%H]`，下半脸填常数 `0.16`）、`half_occlusion`（左下嘴部 `[56%H:, :54%W]` 填常数 `0.28`）、`turn_away`（`8` 帧渐进偏航透视水平压缩至 `22%W` 并背景覆盖下脸）；
- **分段防零除 `SI-SDRi` 保持率公式**：记桶内无遮挡基线均值 $u_{\text{mean}}$、遮挡均值 $o_{\text{mean}}$：

$$\mathrm{Retention}(\%) = \begin{cases} \mathrm{clip}\!\left(100 \cdot \dfrac{o_{\text{mean}}}{u_{\text{mean}}},\; -100.0,\; 150.0\right), & u_{\text{mean}} > 0.25\;\text{dB} \\[10pt] \mathrm{clip}\!\left(100 \cdot 10^{(o_{\text{mean}} - u_{\text{mean}}) / 10},\; 0.0,\; 150.0\right), & u_{\text{mean}} \le 0.25\;\text{dB} \end{cases}$$

## 4. 纯实数 `opset 17` ONNX 三模式导出架构与生产核验回执

### 4.1 `StatefulStep40msONNXWrapper` 自回归流式推理数据流图

```mermaid
flowchart LR
    IN_A["实时音频输入 audio_chunk_640 (1, 640)"] --> WOLA_A["纯实数 WOLA 分析 RealDFTMatrix (320点 MatMul, 无 Unfold)"]
    IN_V["实时视频输入 video_frame_112 (1, 1, 3, 112, 112)"] --> VIS_S["帧独立双流 ConvNeXt + 左缓冲 TCN + lip_rel_head"]
    ST_IN["15 个 O(1) float32 状态输入 (总计 375,300 Bytes)"] --> WOLA_A
    ST_IN --> VIS_S
    WOLA_A --> SEP["36带 ERB -> 前2层因果块 -> 先读后写声纹记忆与6维pVAD -> 后2层因果块 -> 无界GLU掩码"]
    VIS_S --> SEP
    ST_IN --> SEP
    SEP --> WOLA_S["纯实数逆变换 RealDFTMatrix + 半正弦重叠相加"]
    WOLA_S --> OUT_D["3 个实时数据输出: est_audio_chunk_640 (1,640), pvad_prob_25hz (1,1), vis_prior_25hz (1,1)"]
    SEP --> ST_OUT["15 个更新后 next_* float32 状态输出 (乒乓回传下一 40ms 周期)"]
    WOLA_S --> ST_OUT
    VIS_S --> ST_OUT
```

### 4.2 三种导出模式精确输入/输出张量契约

1. **模式一：`streaming_step_40ms`（默认生产流式部署，17 输入 / 18 输出，固定形状 `float32`）**：

| 输入序号 | 输入张量名 | 精确形状 | 输出序号 | 输出张量名 | 精确形状 |
| ---: | :--- | :--- | ---: | :--- | :--- |
| `0` | `audio_chunk_640` | `(1, 640)` | `0` | `est_audio_chunk_640` | `(1, 640)` |
| `1` | `video_frame_112` | `(1, 1, 3, 112, 112)` | `1`, `2` | `pvad_prob_25hz`, `vis_prior_25hz` | `(1, 1)`, `(1, 1)` |
| `2..3` | `ana_cache`, `syn_cache` | `(1, 160)`, `(1, 160)` | `3..4` | `next_ana_cache`, `next_syn_cache` | `(1, 160)`, `(1, 160)` |
| `4..5` | `vis_tcn_cache_{0,1}` | `(1, 192, 2)`, `(1, 192, 4)` | `5..6` | `next_vis_tcn_cache_{0,1}` | `(1, 192, 2)`, `(1, 192, 4)` |
| `6, 8` | `early_gru_h_{0,1}` | `(1, 36, 128)` | `7, 9` | `next_early_gru_h_{0,1}` | `(1, 36, 128)` |
| `7, 9` | `early_conv_c_{0,1}` | **`(36, 256, 2)`** | `8, 10` | `next_early_conv_c_{0,1}` | **`(36, 256, 2)`** |
| `10, 12` | `late_gru_h_{0,1}` | `(1, 36, 128)` | `11, 13` | `next_late_gru_h_{0,1}` | `(1, 36, 128)` |
| `11, 13` | `late_conv_c_{0,1}` | **`(36, 256, 2)`** | `12, 14` | `next_late_conv_c_{0,1}` | **`(36, 256, 2)`** |
| `14..16` | `mem_init`, `mem_ema`, `mem_has_init` | `(1, 96)`, `(1, 96)`, `(1, 1)` | `15..17` | `next_mem_{init,ema,has_init}` | `(1, 96)`, `(1, 96)`, `(1, 1)` |

2. **模式二：`streaming_batch`（流式模型整段批验证，`StreamingBatchONNXWrapper`）**：
   - 输入：`mixture_audio (1, T_f * 640)`、`target_video (1, T_f, 3, 112, 112)`；
   - 输出：`est_audio (1, T_f * 640)`、`pvad_prob_25hz (1, T_f)`、`vis_prior_25hz (1, T_f)`。
3. **模式三：`offline_window`（离线大模型纯实数整窗导出，`LargeOfflineRealONNXWrapper` + `RealCenteredSTFT512`）**：
   - 采用 `256` 点两侧 `reflect` 填充 + `(257, 1, 512)` 实/虚 `Conv1d(stride=160)` 分析与 `ConvTranspose1d(stride=160)` 重叠相加除以 `win_sq_kernel` 包络重构，输入输出名称与 `streaming_batch` 一致。

### 4.3 双层误差熔断门禁与 `dev_a800_2gpus` 生产流式模型实测导出回执

`export_and_verify_avtse_onnx` 执行 `verify_pure_real_onnx_graph`（强制 `Complex64/128` 张量数 = `0`，`DFT/STFT` 算子数 = `0`）并设运行时硬熔断阈值 `max_wav_err <= 5e-4`（流式单测进一步收紧至 `< 5e-5`）。在 `dev_a800_2gpus` 上对生产规格 `CausalAVSubbandStreamNet`（`configs/streaming_a800.yaml`）实测导出的伴随证书 `/root/group-shared/voiceprint/exp/avtse_trainer/onnx_exports/causal_av_subband_stream_step40ms.onnx.meta.json` 精确记录如下：

```json
{
  "onnx_path": "/root/group-shared/voiceprint/exp/avtse_trainer/onnx_exports/causal_av_subband_stream_step40ms.onnx",
  "onnx_size_mb": 9.682,
  "mode": "streaming_step_40ms",
  "verify_steps": 25,
  "ort_max_abs_wav_err": 4.470348358154297e-08,
  "ort_max_abs_pvad_err": 5.960464477539063e-08,
  "opset_version": 17,
  "num_nodes": 3781,
  "zero_complex_tensors": true,
  "zero_dft_ops": true
}
```

### 4.4 C++ / 嵌入式端侧部署工程接入要点

1. **HWC 到 5D NCHW 显式转置**：摄像头/裁剪器产出的 `(112, 112, 3)` `uint8` RGB 图像必须先除以 `255.0f` 转为 `[0.0f, 1.0f]`，并按通道重排为平面布局 `(1, 1, 3, 112, 112)`（即 `R` 平面 `12544` 浮点数 → `G` 平面 `12544` 浮点数 → `B` 平面 `12544` 浮点数），切勿对交错 HWC 内存直接强转形状。
2. **零拷贝乒乓状态缓冲（Ping-Pong State Arena）**：C++ 侧可预分配两块各 `375,300 Bytes` 的对齐连续内存池并使用 `Ort::Value::CreateTensor<float>` 绑定全部 15 个状态输入与 15 个 `next_*` 输出，每完成一个 `40 ms` 步仅需交换输入/输出指针（`std::swap(state_ping, state_pong)`），全程零堆内存分配与零 `memcpy` 开销；切换新通话会话或目标人物切换时将当前状态池清零即可瞬间复位。
