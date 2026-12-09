# 1. 同源双流视觉架构与零 `fairseq` 依赖的原生 `AV-HuBERT` 加载机制

## 1.1 为什么“全脸 `112×112` 原位派生 `88×88` 嘴唇”是长视频静音抑制型 AV-TSE 的最优视觉范式？

在长视频音视频目标说话人提取（Long-Form AV-TSE）中，单一视觉尺度无法同时兼顾**音素级高频对齐**与**静音反例抑制**：

1. **预训练 `AV-HuBERT` 强依赖 `88×88` 嘴部特写尺度**：Meta 官方 `AV-HuBERT`（`large_vox_iter5.pt` / `base_vox_iter5.pt`）的 `3D-Conv (5×7×7) + ResNet18 (PReLU)` 视觉前端是在 68 点对齐后的 `88×88` 灰度嘴唇特写上训练的（嘴宽约占 52~56 像素）。若把 `112×112` 全脸直接塞入 `AV-HuBERT`，嘴部空间占比缩小 4 倍以上，会触发严重的预训练特征排异（Transplant Rejection）。
2. **纯局部嘴唇特写丢失了“真假唇动判别”与“抗遮挡”上下文**：
   - **真发声 vs 非发声唇动（微笑/咀嚼/抿嘴）**：真实发声必然伴随**下颌骨下沉（Jaw Drop）与面颊咬肌牵拉**，而非发声唇动仅限于口轮匝肌微动。
   - **倾听态点头反例**：多人对话中目标人闭嘴点头倾听时，全脸流能直接识别倾听姿态并将并行 `pVAD` 头压死到 0。
   - **嘴部局部遮挡（麦克风/手托下巴/水杯）**：当嘴唇被遮挡时，全脸流通过 `vis_prior` 与门控权重 $\alpha_t \in [0, 1]$ 自动降低嘴唇流权重，平滑切换至声纹记忆维持提取。

由于上游 `avtse-data-engine` 采用 `CANONICAL_112_KPS5` 五点刚性相似变换将左、右嘴角严格锚定在 `(41.55, 87.37)` 与 `(70.73, 87.20)`（嘴中心恒定为 `(56, 85)`），`avtse-trainer` 在 GPU `forward()` 内直接对 `target_video[:, :, :, 57:112, 28:84]` 做原位张量切片、ITU-R BT.601 灰度转换、双线性重采样至 `88×88` 及 `(x - 0.421) / 0.165` 标准化，**零运行时关键点检测开销**即可同时驱动 `AV-HuBERT` 嘴唇流与轻量全脸流。

## 1.2 零 `fairseq` 依赖加载官方 `AV-HuBERT` 权重的三大底层细节

传统复现仓库依赖老旧的 `fairseq`（通常锁死 Python 3.8 与旧版 `omegaconf`/`hydra`），在 Python 3.10+ / PyTorch 2.10 + CUDA 12.8 环境中极难编译共存。`src/avtse_trainer/models/avhubert_native.py` 实现了纯 PyTorch 2.10 原生加载器：

1. **自定义 `_FairseqBypassUnpickler`**：在 `torch.load` 反序列化时自动将 `ckpt["cfg"]` 中的 `fairseq.*` / `omegaconf.*` 对象映射为空壳占位类，直接无损读取 `ckpt["model"]` 权重字典，同时自动兼容预训练权重（无前缀）与微调权重（带 `w2v_encoder.w2v_model.` 前缀）。
2. **精确对齐 `AVHubertModel` 模态拼接顺序**：在官方 `AVHubertModel`（`modality_fuse='concat'`）中，音频分支排在前 `D` 维、视频分支排在后 `D` 维：
   $$h_{\text{cat}} = \text{Concat}\big([\mathbf{0}_{B \times D \times T},\; f_{\text{video}}(V_{\text{lip}})],\; \text{dim}=1\big)$$
   随后依次通过 `LayerNorm(2D)` 与 `post_extract_proj(2D -> D)`。若颠倒拼接顺序，视频特征将错误乘到音频投影半区导致预训练语义完全失效。
3. **`dim=2` 权重归一化分组位置卷积与 `LoRA` 低秩微调**：原生复现了 `encoder.pos_conv.0` 在核维度 `dim=2` 上的权重归一化（`weight_g: (1, 1, 128)`, `weight_v: (D, D/16, 128)`）与 `SamePad(128)` 尾部裁剪，并支持在冻结 3 亿参数主干的同时向 `q_proj / v_proj` 注入秩 `r=8` 的 `LoRA` 适配器（可训练参数不到 `0.8M`）。
