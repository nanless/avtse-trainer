# 四轮深度自我反思与架构拷问实录（Four-Round Critical Self-Reflection & Code Audit Log）

为确保 `avtse-trainer` 的 **离线极限性能版（`Large`）** 与 **低延迟严格因果流式版（`Streaming / Small`）** 达到工业与学术最高水准，我们在完成 8 路并行子代理调研与基线代码逐行审查后，执行了 **四轮系统性批判与自我拷问**（严格排查每一处**遗漏 Omissions**、**错误 Errors** 与 **冗余 Redundancies**），并将全部反思结论直接转化为代码架构决策。

## 第一轮反思：视觉表征层级、全脸-唇部耦合与流式前端算力/前瞻陷阱

### 1.1 拷问：直接取 `AV-HuBERT Large` 第 18 层或最后第 24 层单层输出是最优解吗？
- **发现的遗漏与偏差**：基线 `avhubert_native.py` 仅支持截断输出单一固定层（`output_layer=18`）。然而 [`Pasad et al. (ICASSP 2023)`](https://www.alphaxiv.org/abs/2211.03929)、[`AV-SUPERB`](https://arxiv.org/html/2309.10787v1) 与 [`BUT CHiME-9 (2026)`](https://arxiv.org/pdf/2604.27436) 证明：`AV-HuBERT` 第 `8~16` 层具有最锐利的 `40 ms` 帧级发音器官闭合边界（对爆破音起止与 `pVAD` 门控至关重要），而第 `17~24` 层提供跨音节协同发音语义来消解同形异音视素（如 `/p, b, m/`）；且不同层的激活范数跨度达数倍，直接相加会被高范数层主导。
- **架构修正（`Large` 版）**：在 `NativeAVHuBERTVisualEncoder` 中实现 **SUPERB 逐层 `LayerNorm` + 可学习温度 Softmax 加权聚合（Layer-Simplex Aggregation）**，结合第 `8~24` 层 `q_proj / v_proj` 的 `Rank-8 LoRA` 与对称深度可分离 `Conv1d` 适配器。实测仅增加约 `0.8M` 可训练参数，即可同时捕获中层 `40 ms` 视素边界锐度与高层跨词上下文。

### 1.2 拷问：流式 `Streaming` 小模型如果保留 3D-Conv 视觉前端或双向适配器，会发生什么？
- **发现的致命错误与算力冗余**：
  1. **隐蔽未来帧泄漏**：标准 `3D-ResNet18` 首层 `Conv3d(kernel=(5,7,7), padding=(2,3,3))` 在 `25 fps` 下每帧偷看 **2 帧未来视频（`+80.0 ms`）**！基线 `SymmetricVisualAdapter` 中的对称 `Conv1d(k=3, pad=1)` + `DWConv1d(k=5, pad=2)` 更是每层再偷看 **3 帧未来视频（`+120.0 ms`）**！
  2. **参数与 MACs 倒挂**：若流式模型携带 `11.2M` 的 `3D-ResNet18`（`~8 GMACs/s`），视觉前端开销将比整个音频分离主干大 `4~8` 倍，彻底违背边缘/实时流式约束。
- **架构修正（`Streaming` 版）**：全新设计 **100% 零未来泄漏的 `CausalDualFaceLipStudentFrontend`**（总推理参数仅 `~0.95M`，视觉算力 `< 0.28 GMACs/s`）：
  - 对原位派生的 `88×88` 灰度唇部与 `112×112` 全脸 RGB 采用并行帧独立（$k_t = 1$）2D Depthwise-ConvNeXt 空间茎（全程 `GroupNorm` / `RMSNorm`，零 `BatchNorm`）；
  - 时序建模采用**严格左填充因果扩张深度可分离 TCN（`CausalDepthwiseTCN`，右侧 padding 严格为 `0`，并支持显式 ring-buffer 状态缓存逐帧流式递推）**；
  - 训练期在 `torch.no_grad()` 下在线加载冻结的 `AV-HuBERT Large` Teacher，以 `L1 + Cosine` 蒸馏损失将 24 层唇语语义注入因果 Student；**推理期彻底剥离 `AV-HuBERT` 与蒸馏投影头**（推理态 `AV-HuBERT` 参数量 = `0`，MACs = `0`）。

## 第二轮反思：时频子带切分、掩码参数化与隐藏的非因果算子排查

### 2.1 拷问：基线用 `Conv2d(stride=(1, 4))` 将 `257` 个频点均匀降采样到 `65` 个通道合理吗？有界 `2.0 * tanh` 复数掩码有问题吗？
- **发现的物理缺陷与冗余**：
  1. **低频基频谐波混叠错误**：均匀 `stride=4` 在 `16 kHz / 512-FFT`（$\Delta f = 31.25\text{ Hz}$）下把相邻 `4` 个频点（`125 Hz` 带宽）粗暴混叠，直接抹平了男声基频 $F_0 \in [85, 140]\text{ Hz}$ 的相邻谐波峰值间隔，重度削弱同性别双人重叠（`SS`）分离能力；同时在 `4~8 kHz` 清擦音区仍保留了过多冗余通道。
  2. **`2.0 * tanh` 相消干涉削顶与音乐噪声**：当目标人与干扰人在某频点反相叠加（$|X_{t,f}| \ll |S_{t,f}|$）时，有界 `tanh` 掩码无法恢复超过 `2.0` 倍混合幅度的目标谐波，产生孤立频谱残缺与金属音乐噪声。
- **架构修正（两版通用升级）**：
  - 引入按带宽分组融合的 **心理声学 ERB 子带切分器（`PsychoacousticERBBandSplit`）**：
    - `Large` 版（`N_fft=512, F=257` -> `K=48` 子带）：`0~750 Hz` 保持 **`24 × 1-bin`（`31.25 Hz` 原生单频点无损谐波分辨率）**，`750 Hz~2 kHz` 采用 `2~4 bins`，`2~8 kHz` 宽带压缩为 `10~22 bins`（精确满足 $\sum_{k=1}^{48} G_k = 257$）；
    - `Streaming` 版（`N_fft=320, F=161` -> `K=36` 子带）：`0~1000 Hz` 保持 **`20 × 1-bin`（`50.0 Hz` 单频点分辨率）**，`1~8 kHz` 按 ERB 压缩为 `16` 个中高频子带（精确满足 $\sum_{k=1}^{36} G_k = 161$），采用按相同带宽 `G` 批量矩阵乘融合内核（避免 36 次零碎小算子启动开销），将分离主干 MACs 压缩 **5 倍以上**！
  - 将有界 `2.0 * tanh` 升级为 **无界 GLU 线性复数比值掩码 + `pVAD` 软门控复数残差头**：$\hat{S}_{t,f} = M_{t,f}^{\text{GLU}} \cdot X_{t,f} + g_t \cdot R_{t,f}$，兼顾反相谐波无损恢复与静音段零偏置输出。

### 2.2 拷问：流式模型里还有哪些极其隐蔽、肉眼容易忽略的“未来信息偷看（Future Leakage）”漏洞？
- **深度排查抓出的 4 处隐蔽非因果算子**：
  1. **`torch.stft(..., center=True)`**：两侧反射填充 $N_{\text{fft}}/2$ 样本，直接偷看 `+10~16 ms` 未来音频！**修复**：流式模型实现专用 `CausalWOLAFilterbank`（`center=False`，左侧显式填充 $W - H = 160$ 零历史缓冲，采用严格正内部匹配 $\sqrt{\text{Hann}}$ 窗保证二阶 COLA $\sum w^2 \equiv 1$ 完美重构，无 NOLA 除零异常）。
  2. **`F.interpolate(..., size=T_stft, mode="linear")`**：在将 `25 Hz` 视觉特征上采样 4 倍到 `100 Hz` STFT 帧率时，线性插值会使用未来第 $k+1$ 帧视频插值当前第 $k$ 帧内的 STFT 子步！**修复**：流式模型严格采用因果零阶采样保持 `repeat_interleave(4, dim=1)`（每帧 `40 ms` 视频仅调制当前已到达的 4 个 `10 ms` STFT 步）。
  3. **全局/序列级归一化（`gLN`）与 `BatchNorm`**：沿时间轴统计均值方差会泄露整句未来能量分布。**修复**：流式模型全网统一采用帧局部、与 batch 无关的 **`RMSNorm` / 单帧频带内 `GroupNorm`**。
  4. **双向说话人记忆与双向注意力**：`Large` 版利用双向 `RoPE` 多头自注意力 + 双向全局置信池化声纹记忆追求离线极限上限；`Streaming` 版则严格采用帧内频带双向（零时间延迟）+ **帧间单向因果 GRU + 左填充因果 `ConvSwiGLU` + 因果三重门控声纹记忆**。

## 第三轮反思：基线代码逐文件 Bug 清扫、损失函数完备性与双卡 DDP 稳定性

### 3.1 拷问：逐行审查现有 `avtse-trainer` 基线代码，存在哪些真实 Bug 或与 `avtse-data-engine` 脱节之处？
我们在逐文件审查中抓出并彻底修复了 **8 项代码级缺陷**：
1. **`data/curated_datamodule.py` 丢弃全部 `.neg.npz` 硬负例资产**：`avtse-data-engine` 将纯 `State B` 静默/非发声唇动切片隔离保存为 `.neg.npz`（无 `.target.wav`），而基线 `if not wav_p.is_file(): continue` 直接跳过了所有 `.neg.npz`，且在已裁剪为纯 `STATE_A_CLEAN` 的正样本 `.npz` 中按 `states in [3,4,5]` 查找静默帧恒为空（真实静默帧存于 `data["silent_face_rgb"]`），还错误传入全局 `silent_face_pool` 而非按说话人锁定的 `silent_face_by_speaker`！**已全面修复**，并新增独立 `train_curated_dirs` / `val_curated_dirs` 配置，直接绑定严格隔离的冷库提纯训练集与测试集。
2. **`engine/inference.py` 丢弃 `min_hold_frames` 参数**：第 117 行写了 `_ = min_hold_frames`，未传给 `InferenceSilenceGateAndMemoryAnchor`，且缺少真正逐帧状态递推的 `infer_causal_streaming` 引擎。**已修复并补齐离线 OLA 与严格因果流式双推理引擎**。
3. **`engine/trainer.py` `grad_accum_steps` 形同虚设**：读取了配置但 `train_one_step` 每步直接 `zero_grad` 与 `step`。**已实现完整梯度累积与末尾余数步冲刷**。
4. **`AdamW` 权重衰减未排除归一化层、偏置、LoRA 与层权重**：对 `LayerNorm / RMSNorm`、`bias`、`LoRA` 矩阵施加 `weight_decay=1e-2` 会侵蚀预训练尺度与层权重分布。**已按参数维度与名称精确拆分 `decay` vs `no_decay` 参数组**。
5. **`ModelEMA` 缺少早期步数预热斜坡（Warmup Ramp）**：固定 `decay=0.999` 在前几百步会让随机初始化权重长期滞留影子参数中。**已升级为 $\mu(k) = \min(\text{decay}, \frac{1+k}{10+k})$ 动态 FP32 EMA**。
6. **声纹记忆库缺少嘴部遮挡可见度门控与初始锚点钉死**：基线仅判断 `pvad >= 0.65`，当画面黑屏/挡嘴且发生误检时可能写入污染特征。**已升级为 `pVAD + vis_prior + anchor_cosine` 三重门控 + 初始锚点 `50%` 残差钉死**。
7. **损失函数单一 STFT 分辨率**：单 `512`-FFT 难以兼顾 `16 ms` 塞音瞬态与 `64 ms` 混响尾音。**已升级为 `MultiResSilenceAwareLoss`（`{256, 512, 1024}` 三分辨率 `FP32` `|S|^0.3` 压缩复数谱 + `30 dB` 软上限尺度敏感 SDR + `-35 dB` 软地板静音惩罚 + `CF-AVSS` 非对称欠估计保护项 $\mathcal{L}_{\text{over}}$）**。
8. **验证评测指标不完整**：基线仅输出 6 项均值指标，缺少 `SQ / SS / QS / QQ` 四态分项、`ESTOI`、`PESQ-WB`、`DNSMOS P.835 (SIG/BAK/OVRL)`、`ReDimNet2-Plus` 目标声纹相似度 `SIM-cos` 与 `pVAD F1 / AUROC`。**已在 `engine/profiler_and_eval.py` 全部补齐**。

## 第四轮反思：评测公平性、流式复杂度诚实度量与数学级因果自证

### 4.1 拷问：如何证明 `Streaming` 小模型的低延迟与流式能力是 100% 物理真实的，而不是靠全序列并行作弊？
- **确立三项硬核可复现工程验证准则（全部写入自动化测试与评测流水线）**：
  1. **数学级零未来泄漏扰动审计（Perturbation Causality Test）**：对任意输入序列在时刻 $t_0$ 之后（音频 $n \ge (t_0+1)\times 640$、视频 $k > t_0$）替换为完全随机高斯噪声，验证 `Streaming` 模型在已定稿输出区间 $0 \dots (t_0+1)\times 640 - (W - H)$ 上的最大绝对误差 **$\max |\hat{y}_A - \hat{y}_B| < 10^{-6}$**（严格零未来泄漏！）。
  2. **逐帧状态流式（`40 ms` 步进）与全序列因果并行等价性验证（Stateful Step Equivalence Test）**：验证携带显式隐藏状态缓存逐块（每次 1 帧视频 + `640` 音频采样）流式推理输出的完整波形，与整条长序列一次性因果前向输出的波形最大绝对偏差 **`< 10^{-5}`**，确保训练态并行加速与部署态逐帧流式 100% 等价！
  3. **全链路端到端诚实复杂度度量**：统计 `Params (M)` 与 `MACs (G/s)` 时，**必须同时计入视觉编码器（含全脸+唇部切片与卷积茎）+ 跨模态融合与声纹记忆 + 时频分离器 + STFT/iSTFT**，并在 `dev_a800_2gpus` 上实测单卡 A800 GPU `batch_size=1` 流式 `RTF` 与单线程 Xeon CPU（`torch.set_num_threads(1)`）`RTF`，绝不只报分离头局部算力！
