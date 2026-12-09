# 3. 双卡 A800 DDP 训练、跨模态蒸馏与长视频 Overlap-Add 流式推理规范

## 3.1 三种可切换视觉模式（一套代码兼顾最高精度与极速线上部署）

通过 `configs/*.yaml` 中的 `visual.mode` 或命令行 `--set visual.mode=...` 一键切换：

| `visual.mode` | 训练期行为 | 推理期行为 | 适用场景 |
| :--- | :--- | :--- | :--- |
| `dual_avhubert_face`（默认） | `88×88` `AV-HuBERT`（冻结+LoRA）+ `112×112` 轻量全脸流 + 遮挡门控融合 | 双流同时运行 | 离线高精度提纯、服务器端 SOTA 分离模型 |
| `distilled_fullface_student` | 冻结 `AV-HuBERT` 作为 Teacher，计算余弦特征蒸馏损失指导 `112×112` 轻量全脸 Student | **完全卸载 `AV-HuBERT`**，仅跑约 `1.8M` 参数全脸编码器 | 低延迟实时流式会议、边缘端与高并发推理（参照 ICLR 2026 Dolphin） |
| `lip_only_avhubert` | 仅运行原位裁剪出的 `88×88` `AV-HuBERT` 嘴唇分支 | 仅运行 `AV-HuBERT` 分支 | 对比消融实验或兼容历史纯唇读管线 |

## 3.2 差分学习率（Differential Learning Rates）与混合精度

`build_differential_optimizer` 自动将可训练参数划分为三个独立学习率组：
- `separator`（`AV-TFGridNetV2` 时频主干与记忆库）：`8e-4 ~ 1e-3`
- `visual_face`（`112×112` 全脸运动学编码器与跨模态对称 Adapter）：`8e-4 ~ 1e-3`
- `avhubert_lora_ft`（`AV-HuBERT` 内部 `LoRA` 权重或解冻顶层）：`1e-4`（10 倍精细慢速微调，严防破坏预训练音素对齐空间）

## 3.3 长视频无归一化 Overlap-Add 流式推理铁律

在 `src/avtse_trainer/engine/inference.py`（`avtse-infer`）中执行任意时长（数分钟至数小时）长视频推理时，严格遵守两条物理准则：
1. **严禁滑窗局部 RMS / Peak 能量归一化**：每个 `16.0s` 窗口（`8.0s` 步长，50% 重叠）直接以原始波形幅度送入模型，输出乘以平方正弦（`Half-Hann`）合成窗做加权 Overlap-Add，防止目标人全静音的窗口把 `-70 dB` 残余底噪放大为满幅噪声脉冲。
2. **施密特触发器双阈值迟滞静音钳位（Schmitt-Trigger Hysteresis Clamping）**：汇总全片 `25Hz` `pVAD` 轨迹后，仅当 $\hat{p}_t \ge 0.45$ 时开启人声通道，仅当持续低于 $0.25$ 时彻底闭合归零（`0.0`），并保留至少 `4` 帧（`160 ms`）最短保持期保护词中爆破音闭塞段不被切断。
