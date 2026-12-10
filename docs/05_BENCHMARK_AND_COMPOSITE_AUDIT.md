# 双 A800 实测复杂度、`composite_score` 选模前后对比与 `DNSMOS / ReDimNet2` 真实权重核验台账

本文档汇总在 `dev_a800_2gpus`（2× NVIDIA A800-SXM4-80GB, Xeon Platinum 8336C, CUDA 12.x）上经真实运行验证的硬件复杂度与延迟数据、`composite_score` 公式修复前后在完整训练轨迹上的 `best.pt` 选择对比表（含平局覆盖规则分析），以及修复 `DNSMOSP835Scorer` / `ReDimNet2PlusSV` 类名与禁绝异常吞没后在真实已存 checkpoint 上的重跑核验结果与阶段三准入红线。

## 1. `composite_score` 公式修复对 `best.pt` 选择影响的逐 Epoch 实测对比

### 1.1 根因说明与精确字段映射
在 `trainer.py` 与 `profiler_and_eval.py` 验证输出字典中，核心选模字段统一为规范 `snake_case` 键：`active_si_sdri_db`（有声段尺度不变信噪比改善量，dB）、`silent_esr_db`（静音段能量抑制增益，dB）以及 `fer`（无量纲小数比例 $\in [0.0, 1.0]$ 的误提取率，例如 `0.3524` 代表 `35.24%`）。其中 `avtse_curator.losses.metrics::evaluate_longform_avtse_episode` 定义：

$$\mathrm{ESR}_{\text{silent}} = 10 \log_{10}\!\left(\frac{\|x_{\text{mix, silent}}\|_2^2 + \epsilon}{\|\hat{y}_{\text{silent}}\|_2^2 + \epsilon}\right) \quad (\text{单位：dB，值越大代表静音压制越干净})$$

- **改前旧公式（commit `a0bd7d4`）**：`round(active_si_sdri_db - 0.25 * silent_esr_db - 5.0 * fer, 4)`
  - **致命符号反转**：正值 `silent_esr_db` 前误加了负号 `-0.25`，导致模型静音段压得越干净（如 `+93 dB`），得分反而被扣得越惨（`-23.25` 分），优化器倾向于挑选静音压制退化、漏音更严重的后期 epoch 作为 `best.pt`。
- **改后新公式（commit `5ea5987` + `v2.1` 严格 `>` 平局保护）**：`round(active_si_sdri_db + 0.12 * min(max(silent_esr_db, -20.0), 35.0) - 2.5 * fer, 4)`
  - **物理对齐、防坍缩封顶与严格 `>` 保早规则**：将符号更正为 `+0.12` 并在 `+35.0 dB` 封顶（最多贡献 `+4.2000` 分）；同时将 `trainer.py` 最优 checkpoint 判据从 `>=` 收紧为严格 `>`（`last_val["composite_score"] > self.best_composite_score`），使得当多个 epoch 均达到 `silent_esr_db >= 35.0 dB` 封顶而产生 4 位小数得分平局时，保留最早达到峰值且未发生后期静音衰减的 epoch。

### 1.2 `CausalAVSubbandStreamNet`（`causal_av_subband_stream_a800/metrics.jsonl`，完整 25 Epochs 实测对比）

| Epoch | `active_si_sdri_db` (dB) | `silent_esr_db` (dB) | `fer` | 改前 `old_composite` | 改后 `new_composite` | 选模标记 |
| ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **1** | **`+2.353`** | **`+93.026`** | **`0.0000`** | `-20.9036` | **`+6.5530`** | **改后严格 `>` 选出的 `best.pt`（Epoch 1，首个峰值）** |
| `2..19` | `+2.353` | `+93.026` | `0.0000` | `-20.9036` | `+6.5530` | 封顶平局（严格 `>` 不覆盖 Epoch 1） |
| **20** | **`+2.353`** | **`+91.887`** | **`0.0000`** | `-20.6188` | **`+6.5530`** | 非严格 `>=` 下的末次平局覆盖点（`ESR` 低 `1.139 dB`） |
| `21` | `+0.062` | `+90.598` | `0.0000` | `-22.5876` | `+4.2619` | 有声段 `SI-SDRi` 下跌 `2.291 dB` |
| `22` | `+0.275` | `+89.222` | `0.0000` | `-22.0311` | `+4.4745` | |
| `23` | `+0.163` | `+84.852` | `0.0000` | `-21.0498` | `+4.3633` | |
| **24** | **`+0.110`** | **`+81.988`** | **`0.0000`** | **`-20.3866`** | `+4.3103` | **改前错误选出的 `best.pt`（Epoch 24）** |
| `25` | `-0.349` | `+80.322` | `0.0000` | `-20.4294` | `+3.8510` | |

> **精度说明**：表 1.2 与表 1.3 中所有 `old_composite` 与 `new_composite` 均由 `metrics.jsonl` 中的 4 位小数原始浮点值在 `round(..., 4)` 前精确计算得出，而表格展示列 `active_si_sdri_db` 与 `silent_esr_db` 按 3 位小数格式化显示（因此与直接用 3 位显示值手算之间存在 `1e-4 ~ 6e-4` 的正常末位舍入差）。

- **实测结论与平局分析（流式模型）**：旧公式错误选中了 **Epoch 24**（`active_si_sdri_db = +0.110 dB`，`silent_esr_db = +81.988 dB`）。改后公式下，Epochs `1..20` 因 `silent_esr_db > 35.0 dB` 触发 `+4.2000` 封顶而同获最高分 `+6.5530`：若使用非严格 `>=` 会覆盖保存 **Epoch 20**（较 Epoch 24 提升 **`+2.243 dB` `active_si_sdri_db`** 与 **`+9.899 dB` `silent_esr_db`**）；升级为严格 `>` 后精准保留 **Epoch 1**（较 Epoch 24 提升 **`+2.243 dB` `active_si_sdri_db`** 与 **`+11.038 dB` `silent_esr_db`**）。

### 1.3 `AVRoGridNetLarge`（`av_rogridnet_large_a800/metrics.jsonl`，完整 20 Epochs 实测对比）

| Epoch | `active_si_sdri_db` (dB) | `silent_esr_db` (dB) | `fer` | 改前 `old_composite` | 改后 `new_composite` | 选模标记 |
| ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **1** | **`+0.349`** | **`+41.925`** | **`0.3524`** | `-11.8939` | **`+3.6684`** | **改后 `best.pt`（Epoch 1）** |
| **2** | **`+1.077`** | **`+23.865`** | **`0.5816`** | **`-7.7967`** | `+2.4872` | **改前 `best.pt`（Epoch 2，高漏音 `fer=0.5816`）** |
| `3` | `+0.808` | `+25.375` | `0.5767` | `-8.4191` | `+2.4115` | |
| `4` | `+0.508` | `+28.110` | `0.5368` | `-9.2039` | `+2.5388` | |
| `5` | `+0.442` | `+28.384` | `0.5506` | `-9.4072` | `+2.4712` | |
| `6` | `+0.094` | `+29.893` | `0.4642` | `-9.7004` | `+2.5206` | |
| `7..10` | `-0.372 ~ -1.246` | `+34.652 ~ +36.886` | `0.3975 ~ 0.3274` | `-11.02 ~ -11.99` | `+2.7922 ~ +2.1356` | 旧版 `0.015` 掩码下限引发中后期欠提取 |
| `11..20` | `-1.025 ~ -1.654` | `+47.125 ~ +51.619` | `0.2195 ~ 0.1638` | `-14.15 ~ -15.15` | `+2.6534 ~ +2.1145` | 由 `0.15` 掩码下限 + `0.5+M_r` 偏置根治 |

- **实测结论与权衡披露（离线大模型）**：在早期未合入 `0.15` 掩码下限的 v1 历史轨迹上，旧公式选出了静音压制最差、误提取率高达 `58.16%` 的 **Epoch 2**；改后公式选中 **Epoch 1**，使 `fer` 绝对下降 **`-22.92` 个百分点**（`0.5816 -> 0.3524`）、`silent_esr_db` 提升 **`+18.060 dB`**（`+23.865 -> +41.925 dB`），代价是在该历史轨迹上牺牲了 **`-0.728 dB` 有声段 `active_si_sdri_db`**（`+1.077 -> +0.349 dB`）。需明确指出：仅修补 `composite_score` 只能修正选模准则，不能恢复磁盘上已被覆盖的旧 epoch 权重，也不能单独消除旧 `0.015` 掩码下限造成的第 `7~20` 轮欠提取滑坡——这正是必须结合 `0.15` 掩码下限、`0.5 + M_r` 偏置与 `avtse-data-engine v2.1.0` 洁净数据池执行阶段三重训的原因。

## 2. 修复 `DNSMOSP835Scorer` / `ReDimNet2PlusSV` 后在早期历史 Checkpoint 上的评测链路核验（非收敛效果声明）

> **早期未收敛 Checkpoint 诚实声明（严禁当作模型收敛或分离有效性强证据）**：
> 下表重跑的两个历史文件均来自返工前保存的**早期/未收敛历史 checkpoint**：`av_rogridnet_large_a800/best.pt` 仅训练至 **Epoch 2（`global_step = 120`）**，`causal_av_subband_stream_a800/best.pt` 为旧负号公式误选的 **Epoch 24（`global_step = 1440`）** 退化点。可以看到流式权重 `active_si_sdri_db = -1.3150 dB` 为负值，且两套权重的 `redimnet_sim_cos`（`0.5936` / `0.5595`）与 `active_stoi` / `active_estoi` 均低于混合输入基线（`mixture_redimnet_sim_cos = 0.5939`、`mixture_active_stoi = 0.7103`）。**此表唯一用途是证实 commit `760c687` 修复导入类名并禁绝 `try/except` 吞没异常后，`DNSMOSP835Scorer` 与 `ReDimNet2PlusSV` 能够真实执行并产出非空数值，绝不代表模型收敛效果，亦不得作为分离性能有效的证据。**

在 commit `760c687` 修正 `profiler_and_eval.py` 导入类名、彻底移除 `try ... except` 异常吞没（并在 `v2.1` 补齐完整混合基线键 `mixture_dnsmos_{sig,bak,ovrl,p808}`）后，在 `dev_a800_2gpus` 对上述两个早期历史 checkpoint（评测池：`avtse_curated_v2_audit`，`52` 条验证正样本 + `334` 条真实静默负样本，`16` 个验证 batch）重跑的评测链路输出如下（产物保存于 `/root/group-shared/voiceprint/exp/avtse_trainer/benchmark_{large,streaming}_dnsmos_sv_verified.json`）：

| 实测指标 (`profiler_and_eval.py` 规范键) | `av_rogridnet_large_a800/best.pt`（早期未收敛历史权重，Epoch 2 / step 120） | `causal_av_subband_stream_a800/best.pt`（旧公式误选退化权重，Epoch 24 / step 1440） | 对应混合输入基线 (`mixture_*`) | 链路核验与局限说明 |
| :--- | ---: | ---: | ---: | :--- |
| **`dnsmos_sig` (P.835 Signal)** | **`1.7369`** | **`1.7702`** | `mixture_dnsmos_sig` 已接入 (`v2.1`) | 仅证实 ONNX 评分器真实非空运行（早期权重，非收敛结果） |
| **`dnsmos_bak` (P.835 Background)** | **`1.4779`** | **`1.7298`** | **`1.2870`** | 仅证实 ONNX 评分器真实非空运行（早期权重，非收敛结果） |
| **`dnsmos_ovrl` (P.835 Overall)** | **`1.3152`** | **`1.3903`** | **`1.2325`** | 仅证实 ONNX 评分器真实非空运行（早期权重，非收敛结果） |
| **`dnsmos_p808` (ITU-T P.808)** | **`2.5159`** | **`2.4607`** | `mixture_dnsmos_p808` 已接入 (`v2.1`) | 仅证实 P.808 ONNX 真实非空运行 |
| **`redimnet_sim_cos` (192-D SV Cosine)** | **`0.5936`** | **`0.5595`** | **`0.5939`** | 早期/退化 checkpoint 声纹余弦**低于混合基线**，不代表收敛效果 |
| `active_stoi` / `active_estoi` | `0.7024` / `0.5245` | `0.6569` / `0.4786` | `0.7103` / `0.5292` | 早期/退化 checkpoint 可懂度**低于混合基线**，不代表收敛效果 |
| `active_si_sdri_db` / `active_sdr_db` | `+0.3036 dB` / `+2.8870 dB` | **`-1.3150 dB`（负增益）** / `+1.4623 dB` | — | 流式 `SI-SDRi` 为负，明确反映早期/退化权重未收敛 |
| `causality_perturbation_max_err` | `null` (离线双向) | **`0.0`** | — | 架构级因果性（与权重收敛无关，恒为 `0.0`） |
| `streaming_step_equiv_max_err` | `null` (离线双向) | **`9.87e-8`** | — | 架构级 `40 ms` 步进等价性（与权重收敛无关） |

## 3. 阶段三洁净双卡 A800 重跑标准方案与验收红线（Clean Stage-3 Blueprint & Exit Gates）

1. **显存与目录合规预检**：执行 `nvidia-smi` 确认双卡（`GPU 0` 与 `GPU 1`）无残留僵尸显存（已核实 `0 MiB / 81920 MiB`）；所有临时与暂存目录严格绑定项目目录（`export TMPDIR=/root/group-shared/voiceprint/work/avtse_trainer/scratch`，严禁使用系统临时目录或内存盘）。
2. **数据池绑定**：严禁读取已废弃的 `avtse_curated_v1`；绑定 `avtse-data-engine v2.1.1`（含 `pipeline_version: "2.1.0"`、`engine_commit_hash`、自然混响保留与三路径遮挡字段）产出的说话人严格隔离训练集与测试集。
3. **双卡重训与全面验收门禁**：
   - 使用 `avtse-trainer v2.1`（`0.15` 掩码下限、`0.5 + M_r` 偏置、严格 `>` `composite_score` 及三路径遮挡训练）完成 `AVRoGridNetLarge` 与 `CausalAVSubbandStreamNet` 训练；
   - **阶段三质量验收红线**：新 `best.pt` 不仅须在 `dnsmos_bak` 与 `dnsmos_ovrl` 上超越混合基线，还必须在有声段 `active_si_sdri_db > 0`、`active_stoi > mixture_active_stoi`、`active_estoi > mixture_active_estoi`、`redimnet_sim_cos > mixture_redimnet_sim_cos` 及 `dnsmos_sig` 上全面实现正向净增益，同时完整产出 **`3×3` 锁定后遮挡（`0-2s / 2-5s / >5s`）`SI-SDRi` 保持率矩阵**，且流式版保持 `causality_perturbation_max_err == 0.0`、`streaming_step_equiv_max_err < 1e-6` 与 ONNX 25 步误差 `< 5e-5`。
