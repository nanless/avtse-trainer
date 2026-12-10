> **文档导航**：[返回仓库主文档 (`../README.md`)](../README.md) · [上一篇：01. 2022–2026 前沿文献调研与架构映射](01_SOTA_SURVEY_2022_2026.md) · **当前：02. 五轮架构批判性反思与缺陷根治台账** · [下一篇：03. 双版本架构数学推导与张量规范](03_LARGE_AND_STREAMING_ARCHITECTURES.md) · [04. 锁定后唇部遮挡降级与纯实数 ONNX 部署](04_OCCLUSION_DEGRADATION_AND_ONNX_DEPLOYMENT.md) · [05. 双卡基准评测与选模法医审计](05_BENCHMARK_AND_COMPOSITE_AUDIT.md)

# 02. 五轮深度架构批判性反思与全代码库 21 项缺陷根治台账

为确保 `avtse-trainer` 的 **离线极限性能版（`AVRoGridNetLarge`）** 与 **低延迟严格因果流式版（`CausalAVSubbandStreamNet`）** 达到工业生产与学术复现的最高严谨度，我们围绕**架构遗漏、算子非因果漏洞、频域混叠、训练坍缩、选模符号错误、ONNX 图兼容性与评测骗分隐患**执行了五轮系统性自我批判与逐行代码审计，并将全部 21 项问题逐一根治且绑定自动化回归测试。

## 1. 第一轮反思：视觉表征层级、全脸-唇部耦合与流式前端隐蔽前瞻陷阱

### 1.1 批判：单取 `AV-HuBERT Large` 第 18 层或第 24 层输出为何不是最优解？
- **诊断发现**：早期视觉接口仅截断输出单一固定层。但 `AV-HuBERT` 第 `8~16` 层具有最锐利的 `40 ms` 发音器官闭合瞬态边界（直接决定塞音起止与 `pVAD` 开关精度），第 `17~24` 层编码跨音节协同发音语义；且 Pre-LN Transformer 各层残差范数随深度递增数倍，直接相加会被高层淹没。
- **根治实现（`models/avhubert_native.py`）**：落地 `AVHuBERTSUPERBLayerPool`（逐层无仿射 `LayerNorm` + 中高层高斯峰值初始化的可学习 Softmax 单纯形加权聚合），并在冻结 `325M` 主干全部有效编码层的 `q_proj / v_proj` 上注入 `Rank-8 LoRA`。

### 1.2 批判：流式 `Streaming` 模型若沿用 `3D-ResNet18` 或对称时序适配器会发生什么？
- **诊断发现**：
  1. **双重未来视频泄漏**：标准 `3D-ResNet18` 首层 `Conv3d(kernel=(5,7,7), padding=(2,3,3))` 在 `25 fps` 下偷看 **2 帧未来视频（`+80.0 ms`）**；对称 `Conv1d(k=3, pad=1)` + `DWConv1d(k=5, pad=2)` 每层再偷看 **3 帧未来视频（`+120.0 ms`）**；
  2. **参数倒挂**：`11.2M` 视觉茎比整个流式音频分离主干大 5 倍以上。
- **根治实现（`models/causal_visual_student.py` & `visual_frontend.py`）**：构建 100% 零未来泄漏的 `CausalDualFaceLipStudent`（并行帧独立 $k_t = 1$ 的全脸 + 唇部 2D Depthwise-ConvNeXt 茎 + 右侧 padding 严格为 `0` 的左填充 `_CausalDilatedTCNBlock`）；训练期通过普通列表 `self._distill_teacher = [teacher]` 在线接收冻结 `AV-HuBERT` 蒸馏，部署期彻底剥离 Teacher（**`0` 个 `AV-HuBERT` 部署参数**）。

## 2. 第二轮反思：低频谐波混叠、掩码削顶、5 类流式泄漏与 ONNX `Unfold` 算子崩溃

### 2.1 批判：均匀 `Conv2d(stride=(1, 4))` 频轴降采样与 `2.0 * tanh` 有界掩码的物理缺陷
- **诊断发现**：均匀 `stride=4` 在 `512`-FFT（$\Delta f = 31.25\text{ Hz}$）下将低频 `125 Hz` 内的 4 个频点强行混叠，直接抹平男声基频 $F_0 \in [85, 140]\text{ Hz}$ 相邻谐波谷底；有界 `2.0 * tanh` 掩码在目标与干扰反相抵消点无法恢复幅度，产生金属音乐噪声。
- **根治实现（`models/erb_bandsplit.py`）**：升级为 Glasberg-Moore 心理声学 ERB 子带切分（离线 `48` 带保前 `15` 个 `1-bin` 窄带，流式 `36` 带保前 `14` 个 `1-bin` 窄带）+ 无偏置 `FeatureRMSNorm` + 恒等中心化无界 `UnboundedGLUCRMHead`。

### 2.2 批判：流式网络中 5 处极隐蔽的未来泄漏与 ONNX 导出算子陷阱清扫
1. **`torch.stft(..., center=True)` 偷看 `+10~16 ms` 未来音频** → 替换为 `CausalWOLASTFT`（`center=False`，显式 `160` 点左历史缓冲，半周期正弦窗 $w[n] = \sin(\pi(n+0.5)/320)$ 满足 $w^2[n] + w^2[n+160] \equiv 1.0$）。
2. **`F.interpolate(..., mode="linear")` 在 `25Hz -> 100Hz` 上采样偷看 `+40 ms` 未来视频** → 替换为严格因果零阶保持 `repeat_interleave(4, dim=1)`。
3. **`BatchNorm` 与全局层归一化（`gLN`）跨时间统计泄漏** → 全网统一为帧局部、与 batch 无关的 `FeatureRMSNorm`、`RMSNorm` 与单帧 `GroupNorm`。
4. **跨时间双向自注意力与双向声纹记忆** → 流式版严格限制为帧内频带双向 BiGRU（`0.0 ms` 时延）+ 帧间单向 `UniGRU` + 左填充 `pad_left=2` 因果 `ConvSwiGLU` + 单步因果 `CausalPinnedSpeakerMemory`。
5. **`CausalWOLASTFT` 中 `Tensor.unfold` 导致 ONNX `opset 17` 导出失败**：
   - *故障机理*：`buf.unfold(-1, 320, 160)` 在 `torch.onnx.export` 中生成复杂的动态跨步子图或 `Unfold` 符号算子，在 `streaming_step_40ms` 下触发 `/Mul_24 ShapeInferenceError`，在 `streaming_batch` 下触发 `SymbolicValueError: Unfold`。
   - *代数等价根治*：利用 $W = 2H = 320$ 的精确 50% 重叠性质，将左填充后的缓冲 `buf`（长度为 $160 \times (N_{\text{hops}} + 1)$）直接重塑为连续半窗序列 `hops = buf.reshape(B, -1, 160)`，再拼接相邻半窗 `frames = torch.cat([hops[:, :-1, :], hops[:, 1:, :]], dim=-1)`。该改写仅使用最基础的 `Reshape + Slice + Concat` 三个核心 ONNX 算子，与原 `unfold` 输出逐比特完全一致！

## 3. 第三轮与第四轮反思：训练器工程完备性与数学级因果自证

- **数据与优化器闭环**：在 `curated_datamodule.py` 中完整接入物理隔离的 `.neg.npz` 静默硬负例池并强制校验训练/验证集说话人零交叉；在 `trainer.py` 中实现完整 `grad_accum_steps` 末尾余数冲刷、按参数名（排除 `norm`, `lora_`, `layer_logits`, `.bias`）解耦 `AdamW` 权重衰减，以及带预热斜坡 $\mu(k) = \min(\text{decay}, \frac{1+k}{10+k})$ 的 FP32 `ModelEMA`。
- **双项数学级硬核自证**：自动化测试与性能探针每次均实测验证 (1) 中点后全随机噪声扰动对已定稿前缀输出的最大影响严格为 **`0.0`**；(2) 全序列并行 `forward()` 与逐 `40 ms` 状态流式 `step_40ms()` 最大绝对误差 **`< 1e-7`**（实测 `9.87e-8`）。

## 4. 第五轮反思（阶段三返工深度复盘）：五大决定性缺陷根治

1. **早期静音局部极小值坍缩（`0.015` 下限 → `0.15` 下限 + `0.5 + M_r` 恒等偏置）**：彻底消除第 0 步 `-36 dB` 初始衰减落入 `-35 dB` 静音软地板死区导致的欠提取滑坡。
2. **`composite_score` 静音抑制项符号反转与平局覆盖（`-0.25 * ESR` → `+0.12 * clip(ESR, -20, 35)` + 严格 `>`）**：修复正值静音压制增益前误加负号导致的逆向选模，并以严格 `>` 保留最早达到封顶峰值的轮次。
3. **外部 ONNX 评分器类名修复与零异常吞没强制守卫**：将错误类名更正为 `DNSMOSP835Scorer` 与 `ReDimNet2PlusSV`，删除 `evaluate_model_full_benchmark` 中一切 `try/except`，并编写 AST 静态语法树扫描单测永久禁止裸 `except` 与评分器异常吞没。
4. **全零静音输出骗取虚假正 `SI-SDRi` 漏洞的发现与 `-30.0 dB` 守卫根治**：
   - *法医级发现*：复盘历史 v1 流式模型日志发现，第 `1..19` 轮模型输出全零静音时，旧版 `_si_sdr_db` 计算 `10 * log10((0 + 1e-12) / (0 + 1e-12)) = 0.0 dB`，在混合输入 `SI-SDR = -2.353 dB` 时竟算出 `0.0 - (-2.353) = +2.353 dB` 的虚假正向改善！
   - *根治方案*：在 `profiler_and_eval.py::_si_sdr_db` 中新增能量与投影非退化硬校验（`e_sh <= max(1e-12, 1e-10 * e_s)` 时直接返回 **`-30.0 dB`**），并新增 `test_profiler_si_sdr_penalizes_all_zero_mute_estimate` 单元测试。
5. **目标锁定后唇部遮挡（全遮挡/半遮挡/转身）持续提取与纯实数 ONNX 闭环**：落地因果 `lip_rel_head`、锁定后诱饵掩码、非对称 `m_init / m_pinned` 声纹记忆、6 维声纹锚定 `pVAD`、`3×3` 反事实保持率矩阵以及纯实数 `opset 17` ONNX 导出。

## 5. 全代码库 21 项审计缺陷与回归单测绑定总表

| 编号 | 所属源码文件 | 缺陷机理简述 | 根治代码实现 | 绑定回归单测函数 |
| ---: | :--- | :--- | :--- | :--- |
| 01 | `models/avhubert_native.py` | 官方权重含废弃 `fairseq` 类反序列化崩溃且单层特征有偏 | `_FairseqBypassUnpickler` + 24 层 `AVHuBERTSUPERBLayerPool` + 全层 `Rank-8 LoRA` | `test_native_avhubert_scratch_and_checkpoint_roundtrip` |
| 02 | `models/causal_visual_student.py` | 3D-Conv 与对称适配器偷看 `+80~200 ms` 未来视频 | 帧独立 2D-ConvNeXt + 左填充 `_CausalDilatedTCNBlock` | `test_causal_visual_student_zero_future_leakage_and_step_equivalence` |
| 03 | `models/visual_frontend.py` | 蒸馏 Teacher 若注册为子模块会导致部署包膨胀 `325M` 参数 | `self._distill_teacher = [teacher]` 列表隔离 + `inference_only=True` 剥离投影头 | `test_streaming_teacher_distillation_excludes_teacher_from_deploy_params` |
| 04 | `models/erb_bandsplit.py` | 均匀 `stride=4` 抹平男声基频低次谐波谷底 | Glasberg-Moore `48/36` 带 ERB 切分（低频 `15/14` 个 `1-bin` 窄带） | `test_erb_band_widths_exact_partition_and_bounds` |
| 05 | `models/erb_bandsplit.py` | `2*tanh` 掩码削顶 + `0.015` 下限第 0 步静音坍缩 | `UnboundedGLUCRMHead`（`0.5 + M_r` + `0.15 + 0.85 * pVAD`） | `test_erb_split_and_unbounded_glu_crm_head` |
| 06 | `models/causal_wola_stft.py` | `center=True` 偷看未来音频；开方对称 Hann 窗有 `-46 dB` 波纹 | `center=False` 半周期正弦窗 $\sin(\pi(n+0.5)/320)$ 满足 $w^2+w^2 \equiv 1$ | `test_causal_wola_perfect_reconstruction_and_step_equivalence` |
| 07 | `models/causal_wola_stft.py` | `buf.unfold(-1, 320, 160)` 触发 ONNX `ShapeInferenceError` / `Unfold` | 改为 `Reshape(B, -1, 160)` + 相邻切片 `Concat` 无损 50% 重叠切帧 | `test_streaming_step_40ms_onnx_zero_complex_and_25step_ort_rollout` |
| 08 | `models/streaming_subband.py` | 线性 `25->100Hz` 插值偷看 `+40 ms` 未来视频 | 因果零阶保持 `repeat_interleave(4, dim=1)` | `test_streaming_model_perturbation_zero_future_leakage_and_step_40ms_equiv` |
| 09 | `models/speaker_memory.py` | 挡嘴或旁人插话期间动态 EMA 声纹记忆渐进漂移串人 | 写入端对比不可变 `m_init` + `c_vis >= 0.40` 硬冻结；读取端对比 `m_pinned` | `test_causal_pinned_speaker_memory_tri_gate_freezes_on_interferer_and_occlusion` |
| 10 | `models/speaker_memory.py` | 残余微弱静态视觉特征在挡嘴时诱导假闭嘴抑制 | `apply_training_post_lock_visual_mask`（50% 置零 / 50% detach 历史静态诱饵） | `test_post_lock_occlusion_memory_freeze_causality_and_loss` |
| 11 | `data/curated_datamodule.py` | 早期漏读 `.neg.npz` 硬负例且未隔离训练/验证说话人 | 完整汇聚 `.neg.npz` 并强制校验训练与验证说话人组零交集 | `test_curated_datamodule_neg_npz_and_separate_val_dirs` |
| 12 | `losses/multires_silence_loss.py` | `bfloat16` 下压缩谱与对数静音项溢出，静音惩罚易吞弱辅音 | 显式退出 AMP `FP32` 计算 + 三分辨率谱 + `CF-AVSS` $\mathcal{L}_{\text{over}}$ + `vis_rel` BCE | `test_multires_loss_cf_avss_over_suppression_and_silent_floor` |
| 13 | `engine/trainer.py` | 归一化层/LoRA 被施加权重衰减、EMA 无预热、梯度累积丢余数步 | `build_differential_optimizer`、`ModelEMA` 斜坡预热与末尾余数步冲刷 | `test_decoupled_weight_decay_ema_ramp_and_grad_accum` |
| 14 | `engine/trainer.py` | `Large` 整包保存 `1.4 GB` 冻结 `AV-HuBERT` 权重浪费磁盘 I/O | `delta_avhubert=True` 仅保存可训练增量权重（`~151.7 MB`） | `test_av_rogridnet_large_factory_train_ckpt_and_ola` |
| 15 | `engine/trainer.py` | `composite_score` 误用 `-0.25 * silent_esr_db` 符号反转且 `>=` 覆盖早期峰值 | 改为 `+0.12 * clip(silent_esr_db, -20, 35) - 2.5 * fer` 并采用严格 `>` | `docs/05` 历史轨迹逐轮复核与 `AVTSETrainer.fit` 验证 |
| 16 | `engine/inference.py` | 施密特静音门缺少最短保持帧切碎词内塞音闭塞期 | `apply_causal_hysteresis_hold(..., min_hold_frames=6)`（`240 ms` 保持期） | `test_causal_hysteresis_min_hold_frames_bridges_short_dip` |
| 17 | `engine/profiler_and_eval.py` | 错误类名被 `try/except` 静默吞没导致缺失 `DNSMOS` 与 `ReDimNet2` | 修正为 `DNSMOSP835Scorer` / `ReDimNet2PlusSV`，删除 `try/except` 并加 AST 守卫 | `test_no_bare_except_anywhere_and_no_try_swallow_in_eval` |
| 18 | `engine/profiler_and_eval.py` | 全零静音输出触发 `(0+eps)/(0+eps)=0 dB` 骗取虚假正 `SI-SDRi` | `_si_sdr_db` 对全零/极微能量估计强制返回 **`-30.0 dB`** | `test_profiler_si_sdr_penalizes_all_zero_mute_estimate` |
| 19 | `engine/profiler_and_eval.py` | 缺乏定量度量锁定后短/中/长时遮挡保持能力的标准协议 | 实现 `evaluate_post_lock_occlusion_matrix` 反事实配对 `3×3` 保持率评测 | `test_evaluate_post_lock_occlusion_3x3_matrix` |
| 20 | `engine/onnx_export.py` | 原生 `DFT / Complex64` 在 TensorRT / 端侧运行时不兼容 | `RealDFTMatrix` + `RealCenteredSTFT512` 纯实数导出与 25 步 ORT 等价校验 | `test_streaming_batch_and_large_offline_real_onnx_export` |
| 21 | `scripts/run_stage3_dual_a800_pipeline.py` & `configs/` | 暂存路径曾引用内存盘或旧 `v1` 数据目录 | 全面迁移至 `/root/group-shared/voiceprint/work/avtse_trainer` 与 `avtse_curated_v2` | 全仓路径合规扫描命中数 `0` |
