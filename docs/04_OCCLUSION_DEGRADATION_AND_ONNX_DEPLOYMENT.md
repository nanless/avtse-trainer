# 目标锁定后唇部遮挡优雅降级、`3×3` 遮挡分段保持率评测与纯实数 ONNX（`opset 17`）部署技术规范

本文档与 `onnx_export.py`、`profiler_and_eval.py`、`speaker_memory.py`、`visual_frontend.py`、`causal_visual_student.py` 及 `streaming_subband.py` 逐行对齐，定义 `avtse-trainer` `v2.1` 面向真实复杂交互场景的两项核心生产能力：
1. **目标说话人锁定后唇部遮挡优雅降级（Post-Lock Lip Occlusion Graceful Audio-Dominant Degradation）**与 **`3×3` 遮挡工况分段 `SI-SDRi` 保持率评测协议**；
2. **零 `Complex64` 张量、零 `DFT/STFT` 算子的纯实数 `opset 17` ONNX 导出架构**及双层等价性门禁验证规范。

## 1. 目标说话人锁定后唇部遮挡场景需求与物理挑战

在真实会议、移动通话、智能眼镜与直播访谈中，模型在最初 `1.5~2.5 s` 通过清晰的音唇同步锁定目标说话人后，目标说话人极易发生以下三类持续发声期间的视觉退化：
- **完全遮挡（`full_occlusion`）**：说话人举起手掌、手持麦克风、水杯或佩戴口罩完全遮住下半脸嘴唇区域（上半脸眼部区域 `[0:50%H]` 仍可见，画面并非全黑，导致传统基于全帧亮度的黑屏检测 `max(I) > 1e-4` 彻底失效，仍误判视觉有效）；
- **半遮挡（`half_occlusion`）**：侧手托腮、麦克风斜挡或边缘裁切遮住约 `50%` 嘴部区域，仅剩单侧嘴角可见，唇动包络信噪比下降；
- **说话人转身（`turn_away`）**：说话人边讲边转向白板、侧后方观众或低头翻阅资料（头部偏航角 `> 60°~90°` 甚至背对镜头），嘴唇完全离开相机视场，但麦克风仍在持续拾取其连续语音。

### 1.1 传统 AV-TSE 模型的两类崩溃机理
1. **视觉假闭嘴误静音（False-Mute Collapse）**：当麦克风或手掌挡住嘴唇时，`88×88` 嘴唇切片呈现静态纹理。未感知遮挡的视觉编码器将其编码为“零唇动闭嘴状态”，通过跨模态 FiLM 与 `pVAD` 强行关闭音频掩码，导致目标说话人声音被瞬间切断。
2. **声纹记忆毒化（Speaker Memory Poisoning）**：若为防止误静音而放宽声纹记忆写入条件，在遮挡期间一旦目标人停顿而旁人插话，动态 EMA 声纹槽会迅速吸纳旁人声纹，导致后续提取目标永久串人。

## 2. 三位一体优雅降级架构（数据 × 训练 × 模型门控融合）

### 2.1 数据侧三路径分层遮挡构造与因果 `lip_rel_head`
1. **数据侧三路径分层注入（配对 `avtse-data-engine v2.1.0`）**：在线 `LongFormAVTSEDataset` 以 `post_lock_occlusion_prob = 0.65` 在保证前段存在无遮挡可见发声锁定期（`t < t_lock`，`1.6~2.4 s`）的前提下，按 **`0.8–2.0 s`（短时）**、**`2.0–5.0 s`（中时）**、**`5.2–10.0 s`（`>5 s` 长时跨句）** `1:1:1` 分层注入 `real_curated`（离线挖掘真实遮挡/转身）、`synthetic_occluder`（保留眼部 `[0:50%H]` 的下半脸遮挡物、`50%` 半平面遮挡、渐进偏航转身）与 `visual_dropout`（零帧/冻结帧），同步输出 `occlusion_type_25hz` 与 `occlusion_severity_25hz` $s_{\text{occ}}(t) \in [0, 1]$。
2. **因果唇部可靠度头（`lip_rel_head`）与双前端视觉 `pVAD` 路由**：
   在 `CausalDualFaceLipStudent`（`causal_visual_student.py`）与 `DualStreamVisualFrontend`（`visual_frontend.py`）中，`lip_rel_head` 精确定义为 `nn.Sequential(nn.Linear(fused_dim + 1, 64), nn.GELU(), nn.Linear(64, 1))`（输入拼接 `fused_dim` 维融合视觉特征与 `+1` 维标量基础非黑屏先验 `vis_prior`，末层线性偏置显式初始化为 **`+2.0`**，初始可靠度 $\sigma(+2.0) \approx 0.8808$）：

$$z_{\text{rel}}(t) = \mathrm{MLP}_{\text{rel}}\!\left([\mathbf{v}_{\text{raw}}(t);\, \mathrm{vis\_prior}(t)]\right), \qquad c_{\text{vis}}(t) = \mathrm{vis\_prior}(t) \cdot \sigma\!\left(z_{\text{rel}}(t)\right) \in [0, 1]$$

   注意两套视觉前端的单模态视觉 `pVAD` 头输入契约差异：`CausalDualFaceLipStudent.pvad_head` 接收 `cat([fused, c_vis.unsqueeze(-1)], dim=-1)`，而 `DualStreamVisualFrontend.visual_pvad_head`（`dual_avhubert_face` 模式）接收 `cat([fused, face_raw], dim=-1)`。训练期由 `MultiResSilenceAwareAVTSELoss` 以 $y_{\text{rel}}(t) = 1 - s_{\text{occ}}(t)$ 施加 BCE 监督（`vis_rel_bce_weight = 0.20`）。
3. **训练期锁定后特征级诱饵掩码（`apply_training_post_lock_visual_mask`）**：
   仅当序列帧数 **`T >= 40`**（`>= 1.60 s` @ `25 Hz`）时以 `mask_prob = 0.30` 触发，采样锁定帧 $t_{\text{lock}} \in [20, \min(60, \lfloor T/2 \rfloor))$，对后续遮挡段按 `50% / 50%` 执行：(a) **50% 硬特征置零**（`v_out = 0, c_out = 0`），或 (b) **50% 静态历史诱饵帧替换**（将锁定期单帧特征 `vis_25hz[b, decoy_t : decoy_t+1].detach()` 复制铺满遮挡段并令 $c_{\text{out}} \sim \mathcal{U}(0, 0.10)$），强制后续网络学会在 $c_{\text{vis}}$ 跌落时彻底忽略静态唇部纹理诱饵。

### 2.2 声纹记忆非对称写入门（`m_init`）与 $c_{\text{vis}} < 0.40$ 硬冻结
在 `CausalPinnedSpeakerMemory`（`speaker_memory.py`）中，写入门控 `admit` 仅在以下条件同时满足时触发：

$$g_{\text{write}}(t) = \mathbb{I}\big[\hat{p}_{\text{pvad}}(t) \ge 0.65\big] \;\land\; \mathbb{I}\big[c_{\text{vis}}(t) \ge 0.40\big] \;\land\; \Big(\neg\mathrm{has\_init}(t) \;\lor\; \big(\langle \mathbf{e}_t, \mathbf{m}_{\text{init}} \rangle \ge 0.30\big)\Big)$$

当嘴部被遮挡导致 $c_{\text{vis}}(t) < 0.40$ 时，记忆写入立即 100% 冻结（`m_init`、`m_ema`、`has_init` 保持遮挡前原值不变）。**关键非对称防漂移设计**：写入门中的余弦准入校验严格对比**不可变的首次锁定锚点 $\mathbf{m}_{\text{init}}$**（`(e * m_init).sum(-1) >= self.min_cos`，而非 `m_ema` 或混合锚点 `m_pinned`），彻底阻断干扰说话人通过 EMA 渐进污染准入基准。

### 2.3 $c_{\text{vis}}$ 门控 FiLM 与“先读后写”复合锚点（`m_pinned`）6 维多模态 `pVAD`
1. **$c_{\text{vis}}$ 门控 FiLM**：进入分离器子带块的视觉特征先缩放为 $\mathbf{v}_{\text{gated}}(t) = c_{\text{vis}}(t) \cdot \mathbf{v}_{\text{raw}}(t)$；当 $c_{\text{vis}}(t) \to 0$ 时，视觉仿射调制平滑退化为恒等直通，消除假闭嘴抑制。
2. **读取阶段复合锚点亲和度（`query_step_affinity` / `compute_affinity`）**：与写入阶段对比 `m_init` 不同，读取阶段构造 L2 归一化的 `50/50` 复合锚点 $\mathbf{m}_{\text{pinned}} = \mathrm{Norm}(0.5\,\mathbf{m}_{\text{init}} + 0.5\,\mathbf{m}_{\text{ema}})$，计算当前帧声学嵌入与复合锚点的余弦亲和度 $s_{\text{mem}}(t) = \langle \mathbf{e}_t, \mathbf{m}_{\text{pinned}} \rangle \cdot \mathbb{I}_{\text{locked}}(t)$，并将全部 **6 路互补特征**拼接送入 `multimodal_pvad_head`：

$$\hat{z}_{\text{pvad}}(t) = \mathrm{MLP}_{\text{pvad}}\!\left(\big[\mathbf{a}_t;\, \mathbf{v}_{\text{gated}}(t);\, c_{\text{vis}}(t) z_{\text{vis-pvad}}(t);\, c_{\text{vis}}(t);\, s_{\text{mem}}(t);\, \mathbb{I}_{\text{locked}}(t)\big]\right)$$

## 3. `3×3` 锁定后遮挡分段保持率评测矩阵（`evaluate_post_lock_occlusion_matrix`）

`profiler_and_eval.py::evaluate_post_lock_occlusion_matrix` 严格按照以下样本准入过滤、空间扰动与分段防零除公式执行反事实配对评测：
- **评测样本准入条件**：锁定窗口固定为前 `lock_duration_sec = 2.0 s`（`lock_f = 50` 帧 @ `25 Hz`）。仅纳入总帧数 **`n_f > lock_f + 15`（即 `> 65` 帧 / `> 2.60 s`）** 且锁定窗内目标活跃语音帧 **`sum(gt_p[:50]) >= 10`（`>= 0.40 s`）** 的样本；
- **3 个锁定后持续时间桶（Elapsed Post-Occlusion Horizons）**：划分为 **`0_2s`**（帧 `[50, 100)`，遮挡后 `0~2 s`）、**`2_5s`**（帧 `[100, 175)`，遮挡后 `2~5 s`）、**`gt_5s`**（帧 `[175, n_f)`，遮挡后 `>5 s`）三个时间桶，且**每个时间桶内有效目标活跃语音帧须满足 `sum(bk_frames) >= 8`（`>= 0.32 s`）** 方才计入该桶统计；
- **3 种确定性空间遮挡模式**（自第 `50` 帧起持续施加）：
  1. `full_occlusion`：保留上半脸眼部 `[0:50%H]`，将 `y0 = int(0.50 * H)` 以下区域填充常数强度 **`0.16`**；
  2. `half_occlusion`：将下半脸左半平面（`y0 = int(0.56 * H)`, `x_mid = int(0.54 * W)`）填充常数强度 **`0.28`**；
  3. `turn_away`：施加 **`8` 帧（`0.32 s`）渐进偏航透视压缩 ramp**（宽度压缩至 `22%W`）并将 `int(0.52 * H)` 以下区域以背景均值覆盖；
- **分段防零除 `SI-SDRi` 保持率公式（含非对称截断上下界）**：记时间桶内无遮挡基线均值 $u_{\text{mean}}$、遮挡后均值 $o_{\text{mean}}$，则：

$$\mathrm{Retention}(\%) = \begin{cases} \mathrm{clip}\!\left(100 \cdot \dfrac{o_{\text{mean}}}{u_{\text{mean}}},\; -100.0,\; 150.0\right), & u_{\text{mean}} > 0.25\text{ dB} \\[10pt] \mathrm{clip}\!\left(100 \cdot 10^{(o_{\text{mean}} - u_{\text{mean}}) / 10},\; 0.0,\; 150.0\right), & u_{\text{mean}} \le 0.25\text{ dB} \end{cases}$$

## 4. 纯实数 `opset 17` ONNX 导出与 25 步流式自回归验证规范

### 4.1 彻底消除 `Complex64` 与 `DFT` 算子的实数正交矩阵投影
`src/avtse_trainer/engine/onnx_export.py` 从 `float64` 三角基底预计算 `float32` 实数变换核，将时频变换 100% 转化为标准实数 `MatMul` / `Conv1d` / `ConvTranspose1d`：
1. **流式版 `RealDFTMatrix`（`N_fft = 320, F = 161`）**：分析变换 `spec_re = frames @ W_cos`，`spec_im = frames @ W_sin`；合成逆变换 `y = spec_re @ M_re + spec_im @ M_im`（直流与奈奎斯特频点权重 $1/320$，其余正频率共轭对称合并权重 $2/320$）。
2. **离线版 `RealCenteredSTFT512`（`N_fft = 512, hop = 160, win = 400, center = True`）**：执行 `256` 点两侧 `reflect` 填充，以 `(257, 1, 512)` 实/虚 `Conv1d(stride=160)` 分析并以 `ConvTranspose1d(stride=160)` 重叠相加除以解析平方窗包络核 `win_sq_kernel` 重构。

### 4.2 `StatefulStep40msONNXWrapper` 17 输入 / 18 输出精确张量契约（`B=1, K=36, num_blocks=4`）

每次推理消费 `2` 个实时数据输入 + `15` 个状态输入（共 **`17` 个输入**），返回 `3` 个实时输出 + `15` 个 `next_*` 状态输出（共 **`18` 个输出**；其中 `*_conv_c_{0,1}` 将子带维 `B * K = 36` 折叠为第 0 维，通道维为 GLU 翻倍后的 `2 * ffn_hidden = 256`，左缓冲长 `2`，故为无前导 `1` 的三维张量 **`(36, 256, 2)`**）：

| 输入序号 | 输入张量名 | 输入形状 (`float32`) | 输出序号 | 输出张量名 | 输出形状 (`float32`) |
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

### 4.3 双层一致性误差门禁与 `<stem>.onnx.meta.json` 伴随证书
1. **静态纯实数图审计（`verify_pure_real_onnx_graph`）**：执行 `onnx.checker.check_model`，全图遍历断言 `DFT / STFT / Complex` 算子数为 `0` 且 `COMPLEX64 / COMPLEX128` 张量数为 `0`。
2. **双层波形等价性阈值与伴随元数据路径**：
   - `export_and_verify_avtse_onnx` 内部硬性熔断门禁为 **`max_wav_err <= 5e-4`**（若 `max_wav_err > 5e-4` 直接抛出 `RuntimeError`），并通过 `out_p.with_suffix(".onnx.meta.json")` 将契约元数据写入同目录下的 **`<stem>.onnx.meta.json`**（例如 `--out-onnx exports/stream.onnx` 产出 `exports/stream.onnx.meta.json`）；
   - 在单元回归测试 `tests/test_onnx_export.py` 中，流式单步（`streaming_step_40ms`，连续 25 步自回归状态回传）与流式批处理（`streaming_batch`）进一步收紧断言至 **`ort_max_abs_wav_err < 5e-5`**（实测 `1e-6` 量级），离线整窗模式（`offline_window`）保持 **`< 5e-4`**。
