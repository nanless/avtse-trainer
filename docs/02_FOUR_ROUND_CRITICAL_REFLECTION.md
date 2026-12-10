# 五轮深度自我反思与架构拷问实录（Five-Round Critical Self-Reflection & Code Audit Log）

为确保 `avtse-trainer` 的 **离线极限性能版（`AVRoGridNetLarge`）** 与 **低延迟严格因果流式版（`CausalAVSubbandStreamNet`）** 达到工业与学术最高水准，我们在完成 8 路并行子代理调研与代码逐行审查后，执行了 **五轮系统性批判与自我拷问**（严格排查每一处**遗漏 Omissions**、**错误 Errors** 与 **冗余 Redundancies**），并将全部反思结论与 `src/avtse_trainer/` 生产标识符 100% 严格对齐。

## 第一轮反思：视觉表征层级、全脸-唇部耦合与流式前端算力/前瞻陷阱

### 1.1 拷问：直接取 `AV-HuBERT Large` 第 18 层或最后第 24 层单层输出是最优解吗？
- **发现的遗漏与偏差**：基线 `avhubert_native.py` 仅支持截断输出单一固定层（`output_layer=18`）。然而 [`Pasad et al. (ICASSP 2023)`](https://www.alphaxiv.org/abs/2211.03929)、[`AV-SUPERB`](https://arxiv.org/html/2309.10787v1) 与 [`BUT CHiME-9 (2026)`](https://arxiv.org/pdf/2604.27436) 证明：`AV-HuBERT` 第 `8~16` 层具有最锐利的 `40 ms` 帧级发音器官闭合边界（对爆破音起止与 `pVAD` 门控至关重要），而第 `17~24` 层提供跨音节协同发音语义来消解同形异音视素（如 `/p, b, m/`）；且不同层的激活范数跨度达数倍，直接相加会被高范数层主导。
- **架构修正（`Large` 版）**：在 `NativeAVHuBERTVisualEncoder` 与 `AVHuBERTSUPERBLayerPool`（`models/avhubert_native.py`）中实现 **SUPERB 逐层无仿射 `LayerNorm` + 可学习 Softmax 单纯形加权聚合（Layer-Simplex Aggregation）**，并在全部有效 Transformer 编码层（24 层全层聚合时为 `layers[0..23]`）的 `q_proj / v_proj` 注入 `Rank-8 LoRA`，配合 `SymmetricVisualAdapter` 捕获全层视素边界锐度与跨词上下文。

### 1.2 拷问：流式 `Streaming` 小模型如果保留 3D-Conv 视觉前端或双向适配器，会发生什么？
- **发现的致命错误与算力冗余**：
  1. **隐蔽未来帧泄漏**：标准 `3D-ResNet18` 首层 `Conv3d(kernel=(5,7,7), padding=(2,3,3))` 在 `25 fps` 下每帧偷看 **2 帧未来视频（`+80.0 ms`）**；`SymmetricVisualAdapter` 中的对称 `Conv1d(k=3, pad=1)` + `DWConv1d(k=5, pad=2)` 更是每层再偷看 **3 帧未来视频（`+120.0 ms`）**！
  2. **参数与 MACs 倒挂**：若流式模型携带 `11.2M` 的 `3D-ResNet18`，视觉前端开销将比整个音频分离主干大数倍，违背边缘/实时流式约束。
- **架构修正（`Streaming` 版）**：全新实现 **100% 零未来泄漏的 `CausalDualFaceLipStudent`**（`models/causal_visual_student.py`）：
  - 对原位派生的 `88×88` 灰度唇部与 `112×112` 全脸 RGB 采用并行帧独立（$k_t = 1$）2D Depthwise-ConvNeXt 空间茎（全程 `GroupNorm` / `RMSNorm`，零 `BatchNorm`）；
  - 时序建模采用**严格左填充因果扩张深度可分离 TCN 块（`_CausalDilatedTCNBlock`，右侧 padding 严格为 `0`，并支持显式左缓冲 `cache` 逐帧流式 `step_frame()` 递推）**；
  - 训练期在 `torch.no_grad()` 下在线加载冻结的 `AV-HuBERT Large` Teacher，以 `L1 + Cosine` 蒸馏损失将 24 层唇语语义注入因果 Student；**推理期彻底剥离 `AV-HuBERT` 与蒸馏投影头**（推理态 `AV-HuBERT` 参数量 = `0`，MACs = `0`）。

## 第二轮反思：时频子带切分、掩码参数化与隐藏的非因果算子排查

### 2.1 拷问：基线用 `Conv2d(stride=(1, 4))` 将 `257` 个频点均匀降采样到 `65` 个通道合理吗？有界 `2.0 * tanh` 复数掩码有问题吗？
- **发现的物理缺陷与冗余**：
  1. **低频基频谐波混叠错误**：均匀 `stride=4` 在 `16 kHz / 512-FFT`（$\Delta f = 31.25\text{ Hz}$）下把相邻 `4` 个频点（`125 Hz` 带宽）粗暴混叠，直接抹平了男声基频 $F_0 \in [85, 140]\text{ Hz}$ 的相邻谐波峰值间隔，重度削弱同性别双人重叠（`SS`）分离能力；同时在 `4~8 kHz` 清擦音区仍保留了过多冗余通道。
  2. **`2.0 * tanh` 相消干涉削顶与音乐噪声**：当目标人与干扰人在某频点反相叠加（$|X_{t,f}| \ll |S_{t,f}|$）时，有界 `tanh` 掩码无法恢复超过 `2.0` 倍混合幅度的目标谐波，产生孤立频谱残缺与金属音乐噪声。
- **架构修正（两版通用升级，`models/erb_bandsplit.py`）**：
  - 引入动态 Glasberg & Moore (1990) **心理声学 ERB 子带切分器（`PsychoacousticERBBandSplit` + `build_erb_band_widths(n_fft, sr=16000, n_bands=K)`）**，按 $\mathrm{ERB}_N(f) = 21.4 \log_{10}(1 + 0.00437 f)$ 等距划分并强制单调最小宽度 $b_k \ge 1$：
    - `Large` 版（`n_fft=512, F=257` -> `K=48` 子带）：最低 `15` 个子带（`0~468.75 Hz`）保持原生 `1-bin`（`31.25 Hz`）单频点谐波分辨率，随后向中高频共振峰与清擦音区平滑指数拓宽（满足 $\sum_{k=1}^{48} b_k = 257$）；
    - `Streaming` 版（`n_fft=320, F=161` -> `K=36` 子带）：最低 `14` 个子带（`0~700 Hz`）保持原生 `1-bin`（`50.0 Hz`）单频点分辨率，中高频平滑拓宽（满足 $\sum_{k=1}^{36} b_k = 161$）；
    - 子带投影采用显式逐子带 `nn.ModuleList`（每个子带包含无偏置 `FeatureRMSNorm(2 * b_k)` + `nn.Linear(2 * b_k, emb_dim)`），将分离主干时频序列轴开销压缩 **5 倍以上**（未来 C++/TensorRT 部署可进一步将相同带宽 $b_k$ 的线性层融合为分组 `bmm`）。
  - 将有界 `2.0 * tanh` 升级为 **`UnboundedGLUCRMHead` 恒等中心化无界 GLU 线性复数比值掩码 + `pVAD` 门控复数残差头**，兼顾反相谐波无损恢复与静音段零偏置输出。

### 2.2 拷问：流式模型里还有哪些极其隐蔽、肉眼容易忽略的“未来信息偷看（Future Leakage）”漏洞？
- **深度排查抓出的 4 处隐蔽非因果算子**：
  1. **`torch.stft(..., center=True)`**：两侧反射填充 $N_{\text{fft}}/2$ 样本，直接偷看 `+10~16 ms` 未来音频！**修复**：流式模型实现专用 `CausalWOLASTFT`（`models/causal_wola_stft.py`，`center=False`，左侧显式填充 $W - H = 160$ 历史缓冲，采用半周期正弦窗 $w[n] = \sin(\pi(n + 0.5)/320)$ 严格满足 $w^2[n] + w^2[n + 160] \equiv 1$ 完美重构，无 NOLA 除零异常）。
  2. **`F.interpolate(..., size=T_stft, mode="linear")`**：在将 `25 Hz` 视觉特征上采样 4 倍到 `100 Hz` STFT 帧率时，线性插值会使用未来第 $k+1$ 帧视频插值当前第 $k$ 帧内的 STFT 子步！**修复**：流式模型严格采用因果零阶采样保持 `repeat_interleave(4, dim=1)`（每帧 `40 ms` 视频仅调制当前已到达的 4 个 `10 ms` STFT 步）。
  3. **全局/序列级归一化（`gLN`）与 `BatchNorm`**：沿时间轴统计均值方差会泄露整句未来能量分布。**修复**：流式模型全网统一采用帧局部、与 batch 无关的 **`RMSNorm` / `FeatureRMSNorm` / 单帧 `GroupNorm`**。
  4. **双向说话人记忆与双向注意力**：`Large` 版利用双向 `RoPE` 多头自注意力 + `BidirectionalVerifiedSpeakerMemory` 追求离线极限上限；`Streaming` 版则严格采用帧内频带双向（零时间延迟）+ **帧间单向因果 `UniGRU` + 左填充因果 `ConvSwiGLU` + `CausalPinnedSpeakerMemory`**。

## 第三轮反思：基线代码逐文件 Bug 清扫、损失函数完备性与双卡 DDP 稳定性

### 3.1 拷问：逐行审查现有 `avtse-trainer` 基线代码，存在哪些真实 Bug 或与 `avtse-data-engine` 脱节之处？
我们在逐文件审查中抓出并彻底修复了 **8 项代码级缺陷**：
1. **`data/curated_datamodule.py` 丢弃全部 `.neg.npz` 硬负例资产**：`avtse-data-engine` 将纯 `State B` 静默/非发声唇动切片隔离保存为 `.neg.npz`（无 `.target.wav`），而早期基线直接跳过了所有 `.neg.npz`，且未绑定按说话人隔离的 `silent_face_by_speaker`！**已全面修复**，并新增独立 `train_curated_dirs` / `val_curated_dirs` 配置，直接绑定严格隔离的冷库提纯训练集与测试集。
2. **`engine/inference.py` 丢弃 `min_hold_frames` 参数**：补齐施密特迟滞门爆破音保持计数，并实现离线半汉宁 OLA `infer_longform_stream` 与严格因果流式 `infer_causal_streaming` 双推理引擎。
3. **`engine/trainer.py` `grad_accum_steps` 形同虚设**：实现完整梯度累积与末尾余数步冲刷。
4. **`AdamW` 权重衰减未排除归一化层、偏置、LoRA 与层权重**：按参数维度与名称（`norm`, `lora_`, `layer_logits`, `.bias`）精确拆分 `decay` vs `no_decay` 参数组。
5. **`ModelEMA` 缺少早期步数预热斜坡（Warmup Ramp）**：升级为 $\mu(k) = \min(\text{decay}, \frac{1+k}{10+k})$ 动态 FP32 EMA。
6. **声纹记忆库缺少嘴部遮挡可见度门控与初始锚点钉死**：升级为 `pVAD + c_vis + anchor_cosine` 三重门控 + 初始锚点 `50%` 残差钉死。
7. **损失函数单一 STFT 分辨率**：升级为 `MultiResSilenceAwareAVTSELoss`（`losses/multires_silence_loss.py`：`{256, 512, 1024}` 三分辨率 `FP32` `|S|^0.3` 压缩复数谱 + `30 dB` 软上限 `0.5*SI-SDR + 0.5*SS-SDR` + `-35 dB` 功率域软地板静音惩罚 + `CF-AVSS` 非对称欠估计保护项 $\mathcal{L}_{\text{over}}$ + `pVAD` & `vis_rel` 双 BCE）。
8. **验证评测指标不完整**：在 `engine/profiler_and_eval.py` 中补齐 `SQ / SS / QS / QQ` 四态分项、`STOI`、`ESTOI`、`DNSMOSP835Scorer` (`SIG/BAK/OVRL` + `P.808`)、`ReDimNet2PlusSV` 目标声纹相似度 `SIM-cos`、`pVAD F1 / AUROC` 与 `3×3` 锁定后遮挡保持率矩阵。

## 第四轮反思：评测公平性、流式复杂度诚实度量与数学级因果自证

### 4.1 拷问：如何证明 `Streaming` 小模型的低延迟与流式能力是 100% 物理真实的，而不是靠全序列并行作弊？
- **确立三项硬核可复现工程验证准则（全部写入自动化测试与评测流水线）**：
  1. **数学级零未来泄漏扰动审计（Perturbation Causality Test）**：对任意输入序列在时刻 $t_0$ 之后替换为完全随机高斯噪声，验证 `Streaming` 模型在已定稿输出区间上的最大绝对误差 **$\max |\hat{y}_A - \hat{y}_B| < 10^{-6}$**（实测为 `0.0`，严格零未来泄漏！）。
  2. **逐帧状态流式（`40 ms` 步进）与全序列因果并行等价性验证（Stateful Step Equivalence Test）**：验证携带显式隐藏状态缓存逐块（每次 1 帧视频 + `640` 音频采样）流式推理输出的完整波形，与整条长序列一次性因果前向输出的波形最大绝对偏差 **`< 10^{-6}`**（实测 `9.87e-8`），确保训练态并行加速与部署态逐帧流式 100% 等价！
  3. **全链路端到端诚实复杂度度量**：统计 `Params (M)` 与 `MACs (G/s)` 时同时计入视觉编码器、跨模态融合、声纹记忆与时频分离器，并在 `dev_a800_2gpus` 上实测单卡 A800 GPU `RTF` 与单线程 Xeon CPU（`torch.set_num_threads(1)`）`RTF`。

## 第五轮反思（阶段三返工复盘）：掩码坍缩、选模公式符号反转、评测异常吞没与锁定后遮挡持久化

在阶段三首轮双卡实训与代码交叉核查中，我们进一步抓出并彻底根治了 **4 项决定成败的深层工程缺陷**：

1. **早期静音局部极小值坍缩（`0.015` 掩码下限 -> `0.15` 下限 + $M_r = 0.5 + \hat{y}_r$ 恒等偏置，commit `5ea5987`）**：
   - *缺陷机理*：当 `UnboundedGLUCRMHead` 零均值初始化（$\hat{y}_r = \text{out}[:, 0] \approx 0$）且外层乘以 `0.015 + 0.985 * pVAD` 时，初始输出衰减高达 `-36 dB`，恰好落入 `-35 dB` 静音软地板零惩罚区，诱导模型通过压低 `pVAD` 滑向欠提取局部极小值。
   - *根治方案*：定义实部掩码 $M_r = 0.5 + \hat{y}_r$（即 `0.5 + out[:, 0]`），并将频谱内部有声下限提升至 `0.15 + 0.85 * pVAD`（保证训练期内部掩码至少保留 `-16.5 dB` 梯度通道，而推理期确认静音段由外层施密特迟滞门 `apply_causal_hysteresis_hold` 彻底置零，故不影响 `>35 dB` 的静音段 `ESR` 压制）。
2. **`composite_score` 静音抑制项符号反转与平局覆盖（`-0.25 * silent_esr_db` -> `+0.12 * clip(silent_esr_db, -20, 35)` + 严格 `>`，commit `5ea5987` & `v2.1`）**：
   - *缺陷机理*：`silent_esr_db` 定义为正值静音抑制增益 $+10\log_{10}(\|x_{\text{mix,sil}}\|^2 / \|\hat{y}_{\text{sil}}\|^2)$（dB，越大越干净），旧公式误用减号 `-0.25 * silent_esr_db` 导致流式模型在 25 轮训练中错误选中静音恶化、有声 `SI-SDRi` 仅 `+0.110 dB` 的 Epoch 24。
   - *根治方案*：修正为 `+0.12 * clip(silent_esr_db, -20.0, 35.0) - 2.5 * fer`，并将 `trainer.py` 最优保存条件收紧为严格 `>`（避免 `silent_esr_db >= 35 dB` 截断平局时后期较低 `ESR` 的 epoch 覆盖早期更高 `ESR` 的 epoch），在流式轨迹上使选出的 `best.pt`（Epoch 1）恢复 `+2.243 dB` `SI-SDRi` 与 `+11.038 dB` 静音抑制（详见 `docs/05_BENCHMARK_AND_COMPOSITE_AUDIT.md`）。
3. **评测器类名拼写错误被 `try ... except` 静默吞没（commit `760c687`）**：
   - *缺陷机理*：`profiler_and_eval.py` 早期误写 `DNSMOSScorer / SpeakerEmbedder` 并包裹在 `except Exception:` 中，导致 `ImportError` 被静默吞掉，v1 评测报告实际缺失 `DNSMOS` 与 `ReDimNet2` 声纹相似度两项关键指标。
   - *根治方案*：修正为 `DNSMOSP835Scorer` 与 `ReDimNet2PlusSV`，彻底删除 `evaluate_model_full_benchmark` 中的 `try/except`，新增 AST 静态禁裸 `except` 扫描与 `FileNotFoundError` 快速失败单测，并在两套真实历史 checkpoint 上重跑验证指标 100% 真实非空产出。
4. **目标锁定后唇部遮挡（全遮挡/半遮挡/转身）持续提取闭环**：
   - *根治方案*：新增受帧级遮挡严重度监督的因果 `lip_rel_head`、训练期锁定后 `30%` 随机特征置零/静态诱饵替换、$c_{\text{vis}}$ 门控视觉 FiLM、`c_vis < 0.40` 声纹记忆硬冻结及“先读后写”声纹亲和度 `pVAD`，并在 `profiler_and_eval.py` 中落地 `evaluate_post_lock_occlusion_matrix`（`full_occlusion / half_occlusion / turn_away` × `0-2s / 2-5s / >5s` 的 **`3×3` `SI-SDRi` 保持率评测矩阵**），同时保持 `step_40ms()` 流式等价误差 `< 1e-6` 与纯实数 `opset 17` ONNX 25 步自回归误差 `< 5e-5`。
