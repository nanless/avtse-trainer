> **文档导航**：[返回仓库主文档 (`../README.md`)](../README.md) · [01. 2022–2026 前沿文献调研与架构映射](01_SOTA_SURVEY_2022_2026.md) · [02. 五轮架构批判性反思与缺陷根治台账](02_FOUR_ROUND_CRITICAL_REFLECTION.md) · [03. 双版本架构数学推导与张量规范](03_LARGE_AND_STREAMING_ARCHITECTURES.md) · [上一篇：04. 锁定后唇部遮挡降级与纯实数 ONNX 部署](04_OCCLUSION_DEGRADATION_AND_ONNX_DEPLOYMENT.md) · **当前：05. 双卡基准评测与选模法医审计**

# 05. 双卡 A800 硬件复杂度、`composite_score` 选模与零输出 `SI-SDR` 法医级审计、早期 Checkpoint 链路核验与全量 36 项单测台账

本文档汇总在 `dev_a800_2gpus`（2× NVIDIA A800-SXM4-80GB, Xeon Platinum 8336C, CUDA 12.x）上经真实运行验证的硬件复杂度与延迟基准、`composite_score` 公式修复前后在完整历史训练轨迹上的 `best.pt` 选择对比与**全零静音输出 `0/0 = 0.0 dB` 骗分现象的法医级深度归因**、早期未收敛历史 Checkpoint 上的 `DNSMOSP835Scorer` / `ReDimNet2PlusSV` 执行链路核验（附严正非收敛声明）、`avtse-benchmark` 输出 JSON 全字段字典，以及全仓 **9 个测试文件共 36 项单元测试函数**的完整回归矩阵。

## 1. `dev_a800_2gpus` 双主力模型实测硬件复杂度、延迟与因果性基准

| 硬件与架构验证维度 | `AVRoGridNetLarge` (`configs/large_a800.yaml`) | `CausalAVSubbandStreamNet` (`configs/streaming_a800.yaml`) |
| :--- | ---: | ---: |
| **总参数量 / 可训练参数量 / 部署参数量** | `333.97 M` 总 / `9.46 M` 可训练 | **`2.20 M` 部署参数**（推理态 `0` 个 `AV-HuBERT` 参数） |
| **磁盘权重 / 纯实数 `opset 17` ONNX 体积** | `delta_avhubert` 增量 `.pt` `~151.7 MB` | 纯实数 `opset 17` ONNX **`9.682 MB`**（`3,781` 节点） |
| **端到端乘加运算量 (`macs_g_per_sec`)** | **`37.19 GMACs/s`** | **`4.37 GMACs/s`**（降低 `8.5×`） |
| **流式状态内存 (`StreamingState`)** | 离线半汉宁滑窗 OLA（`12.0 s` 窗 / `6.0 s` 跳步） | **`375,300 Bytes`（`366.50 KiB`，15 个张量，严格 $O(1)$）** |
| **算法固有延迟（硬件无关）** | `12,000 ms` 运行时 OLA 窗（`latency_report` 静态基准 `16,000 ms`） | **`10.0 ms` WOLA / `50.0 ms` `25 fps` 双模态锁步** |
| **NVIDIA A800-80GB 批推理 `RTF` (`B=1`)** | **`0.029`**（超实时 `34×`） | **`0.019`**（超实时 `52×`，物理响应延迟 `50.76 ms`） |
| **单核单线程 Xeon 8336C CPU `RTF` (`num_threads=1`)** | `1.42`（离线） | **`0.83 < 1.0`**（单核 CPU 实时，物理响应延迟 `83.20 ms`） |
| **中点后全随机噪声扰动因果泄漏最大误差** | 双向注意力（`null`） | **`0.0`**（逐比特严格零未来泄漏） |
| **批前向 `forward()` vs `step_40ms()` 最大误差** | 不适用（`null`） | **`9.87e-8`**（`< 1e-6`） |
| **`opset 17` ONNX 25 步 ORT 自回归最大误差** | `< 5.0e-4` | **`4.4703e-8`**（`pVAD` 误差 `5.9605e-8`） |

## 2. `composite_score` 选模公式修复与历史流式全零输出 `+2.353 dB` 法医级审计

### 2.1 选模公式符号反转根因与严格 `>` 平局保早规则

在验证输出中，`silent_esr_db` 定义为**正值静音能量压制增益** $\mathrm{ESR}_{\text{silent}} = 10\log_{10}((\|x_{\text{mix,sil}}\|_2^2 + \epsilon)/(\|\hat{y}_{\text{sil}}\|_2^2 + \epsilon))$（dB，越大越干净），`fer` $\in [0.0, 1.0]$ 为小数比例误提取率：
- **旧版错误公式（commit `a0bd7d4`）**：`round(active_si_sdri_db - 0.25 * silent_esr_db - 5.0 * fer, 4)` —— 正值 `silent_esr_db` 前误加负号 `-0.25`，静音压制越干净扣分越重；
- **修复后生产公式（commit `5ea5987` + `v2.1` 严格 `>`）**：`round(active_si_sdri_db + 0.12 * min(max(silent_esr_db, -20.0), 35.0) - 2.5 * fer, 4)`，同时 `trainer.py` 采用严格 `>` 更新 `best.pt`，防止 `+35.0 dB` 封顶平局时后期退化轮次覆盖早期峰值。

### 2.2 历史 v1 `CausalAVSubbandStreamNet`（25 Epochs `metrics.jsonl`）对比与全零静音骗分法医归因

| Epoch | `active_si_sdri_db` (dB) | `silent_esr_db` (dB) | `fer` | 旧公式 `old_composite` | 新公式 `new_composite` | 选模行为与法医诊断 |
| ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **1** | `+2.353`（旧 `0/0` 静音伪分） | `+93.026` | `0.0000` | `-20.9036` | **`+6.5530`** | 新公式严格 `>` 选出的首个峰值（但系旧 `0.015` 下限全零输出伪分，见下方法医归因） |
| `2..19` | `+2.353`（恒定不变） | `+93.026` | `0.0000` | `-20.9036` | `+6.5530` | 连续 19 轮 4 位小数完全恒定——全零静音坍缩铁证 |
| **20** | `+2.353` | `+91.887` | `0.0000` | `-20.6188` | `+6.5530` | 非严格 `>=` 下的末次平局点（`ESR` 已降 `1.139 dB`） |
| `21..23` | `+0.062 ~ +0.275` | `+90.598 ~ +84.852` | `0.0000` | `-22.59 ~ -21.05` | `+4.2619 ~ +4.4745` | 网络开始脱离全零死区尝试开口 |
| **24** | **`+0.110`** | **`+81.988`** | **`0.0000`** | **`-20.3866`** | `+4.3103` | **旧负号公式选出的 `best.pt`（因 `ESR` 恶化扣分变少而当选）** |
| `25` | `-0.349` | `+80.322` | `0.0000` | `-20.4294` | `+3.8510` | 未收敛结束 |

> **法医级深度归因披露（为何历史流式轨迹第 `1..19` 轮会出现完全恒定的 `+2.353 dB` `SI-SDRi`？）**：
> 仔细审视上表可见一个反常现象：第 `1` 至第 `19` 轮的 `active_si_sdri_db = +2.353 dB`、`silent_esr_db = +93.026 dB`、`fer = 0.0000`（以及日志中的 `pvad_f1 = 0.0`）到小数点后 4 位丝毫未变！根源在于两处历史缺陷的耦合：
> 1. 当时 v1 代码尚未使用 `0.5 + M_r` 与 `0.15` 掩码下限（旧下限仅 `0.015`），导致流式模型在前 19 轮预测 `pVAD < close_thresh`，经迟滞门钳位后输出波形**全为精确数字零 `zeros`**；
> 2. 旧版 `SI-SDR` 计算式 `10 * log10((||proj||^2 + eps) / (||err||^2 + eps))` 在输入全零向量时得到 `10 * log10(eps / eps) = 0.0 dB`。而该验证集混合音频的平均信干比恰好为负数（`mix_si_sdr = -2.3530 dB`），于是全零静音输出竟被算出了 `0.0 - (-2.3530) = +2.3530 dB` 的**虚假正 `SI-SDRi`**！
>
> **双重根治措施（现已全仓生效并由单测锁定）**：(a) 模型侧升级为 `0.5 + M_r` 恒等偏置与 `0.15 + 0.85 * pVAD` 内部下限，阻断第 0 步全静音死区；(b) 评测侧在 `avtse-trainer`（`profiler_and_eval.py::_si_sdr_db`）与 `avtse-data-engine`（`metrics.py::compute_si_sdr_db`）中同步加入**零能量硬惩罚守卫**：只要估计能量 $e_{\hat{s}} \le \max(10^{-12}, 10^{-10} e_s)$，立即返回 **`-30.0 dB`**（此时全零输出的 `SI-SDRi` 为 `-30.0 - (-2.353) = -27.647 dB`），从数学上永久杜绝静音坍缩模型骗取高 `composite_score`！

### 2.3 历史 v1 `AVRoGridNetLarge`（20 Epochs `metrics.jsonl`）对比

| Epoch | `active_si_sdri_db` (dB) | `silent_esr_db` (dB) | `fer` | 旧公式 `old_composite` | 新公式 `new_composite` | 选模标记 |
| ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **1** | **`+0.349`** | **`+41.925`** | **`0.3524`** | `-11.8939` | **`+3.6684`** | **新公式选出的历史 `best.pt`（`FER` 降低 22.92 个百分点）** |
| **2** | **`+1.077`** | **`+23.865`** | **`0.5816`** | **`-7.7967`** | `+2.4872` | **旧公式选出的历史 `best.pt`（严重漏音 `FER = 58.16%`）** |
| `3..6` | `+0.808 ~ +0.094` | `+25.375 ~ +29.893` | `0.5767 ~ 0.4642` | `-8.42 ~ -9.70` | `+2.4115 ~ +2.5388` | |
| `7..20` | `-0.372 ~ -1.654` | `+34.652 ~ +51.619` | `0.3975 ~ 0.1638` | `-11.02 ~ -15.15` | `+2.7922 ~ +2.1145` | 旧 `0.015` 掩码下限导致中后期欠提取滑坡 |

## 3. 早期未收敛历史 Checkpoint 上的 `DNSMOS / ReDimNet2` 链路核验（严正非收敛声明）

> **早期未收敛 Checkpoint 诚实声明（严禁当作模型收敛或修复有效性的强证据）**：
> 下表对应的两个历史 JSON 文件（`benchmark_{large,streaming}_dnsmos_sv_verified.json`）均基于返工前保存的**早期未收敛或旧公式误选退化权重**：`av_rogridnet_large_a800/best.pt` 仅训练至 **Epoch 2（`global_step = 120`）**，`causal_av_subband_stream_a800/best.pt` 为旧负号公式误选的 **Epoch 24（`global_step = 1440`）**。可以看到流式权重 `active_si_sdri_db = -1.3150 dB` 为负增益，且两套权重的 `redimnet_sim_cos`（`0.5936` / `0.5595`）与 `active_stoi` / `active_estoi` 均低于混合输入基线（`0.5939`、`0.7103`）。**此表唯一作用是核实 commit `760c687` 修正类名并删除 `try/except` 后，`DNSMOSP835Scorer` 与 `ReDimNet2PlusSV` ONNX 评分器能够真实运行并产出非空数值，绝不代表收敛模型效果。**

| 评测输出规范键名 | `Large` 早期历史权重 (`Ep 2 / step 120`) | `Streaming` 早期退化权重 (`Ep 24 / step 1440`) | 混合输入基线 (`mixture_*`) | 链路核验与真实局限说明 |
| :--- | ---: | ---: | ---: | :--- |
| `dnsmos_sig` / `dnsmos_bak` / `dnsmos_ovrl` | `1.7369` / `1.4779` / `1.3152` | `1.7702` / `1.7298` / `1.3903` | `BAK 1.2870` / `OVRL 1.2325` | 仅证实 P.835 ONNX 真实非空执行（早期权重，非收敛结果） |
| `dnsmos_p808` | `2.5159` | `2.4607` | `mixture_dnsmos_p808` 已补齐 | 仅证实 P.808 ONNX 真实非空执行 |
| `redimnet_sim_cos` (`192-D` SV) | `0.5936` | `0.5595` | **`0.5939`** | 均**低于混合基线**，如实反映早期/退化权重尚未收敛 |
| `active_stoi` / `active_estoi` | `0.7024` / `0.5245` | `0.6569` / `0.4786` | **`0.7103` / `0.5292`** | 均**低于混合基线**，如实反映早期/退化权重尚未收敛 |
| `active_si_sdri_db` / `active_sdr_db` | `+0.3036 dB` / `+2.8870 dB` | **`-1.3150 dB`（负值）** / `+1.4623 dB` | `0.0000 dB` | 流式 `SI-SDRi` 为负，严禁充当模型性能有效证据 |

## 4. `avtse-benchmark` 输出 JSON 全字段字典规范

| 顶层分区 | 核心键名 | 单位 / 范围 | 精确计算定义 |
| :--- | :--- | :--- | :--- |
| `checkpoint_meta` | `epoch`, `global_step` | `int` | 被评测 `.pt` 权重保存时的精确训练轮次与优化步数 |
| `pool_stats` | `train_clean_clips`, `val_clean_clips`, `silent_negative_clips` | `int` | 训练集正样本数、说话人隔离验证集正样本数及汇聚的 `State-B` 静默负例总数 |
| `hardware` | `total_params_m`, `trainable_params_m`, `deploy_params_m`, `macs_g_per_sec` | `M`, `GMACs/s` | 总参数、可训练参数、剥离蒸馏 Teacher 后的部署参数及每秒十亿次乘加数 |
| `hardware` | `gpu_batch_rtf`, `gpu_step_40ms_rtf`, `cpu_1thread_rtf` | 无量纲比值 | `< 1.0` 代表快于实时（处理耗时 / 音频物理时长） |
| `hardware` | `causality_perturbation_max_err`, `streaming_step_equiv_max_err` | 线性幅度误差 | 未来随机噪声扰动最大泄漏误差（流式恒为 `0.0`）与 `step_40ms` 等价误差 |
| `metrics` | `active_si_sdri_db`, `active_sdr_db`, `sq_si_sdri_db`, `ss_si_sdri_db` | `dB` | 全局有声段、`SQ` 独白态与 `SS` 多人重叠态信噪比提升（含 `-30 dB` 零输出守卫） |
| `metrics` | `silent_esr_db`, `qs_esr_db`, `silent_output_power_dbfs`, `qq_dbfs`, `quiet_csr`, `fer` | `dB / dBFS / [0,1]` | 静默段能量抑制比、残余绝对功率、安静帧达标率与误提取率 `FER` |
| `metrics` | `active_stoi`, `active_estoi`, `dnsmos_{sig,bak,ovrl,p808}`, `redimnet_sim_cos`（及对应 `mixture_*`） | `[0,1] / [1,5] / [-1,1]` | 短时客观可懂度、ITU-T P.835/P.808 音质分及 `192` 维目标声纹余弦相似度 |
| `occlusion_3x3_benchmark` | `matrix_3x3.{full_occlusion,half_occlusion,turn_away}.{0_2s,2_5s,gt_5s}` | `dB` & `%` | 每个单元格含 `count`, `unoccluded_si_sdri_db`, `occluded_si_sdri_db`, `delta_si_sdri_db`, `si_sdri_retention_pct` |

## 5. `avtse-trainer` 全仓 9 个测试文件共 36 项 `pytest` 单元测试完整清单

| 序号 | 所属测试文件 (`tests/`) | 单元测试函数名 (`def test_*`) |
| ---: | :--- | :--- |
| 1 | `test_avhubert_and_dual_visual.py` | `test_native_avhubert_scratch_and_checkpoint_roundtrip` |
| 2 | `test_avhubert_and_dual_visual.py` | `test_dual_stream_visual_frontend_all_three_modes` |
| 3 | `test_erb_and_large_rogridnet.py` | `test_erb_band_widths_exact_partition_and_bounds` |
| 4 | `test_erb_and_large_rogridnet.py` | `test_erb_split_and_unbounded_glu_crm_head` |
| 5 | `test_erb_and_large_rogridnet.py` | `test_superb_layer_pool_and_rope_swiglu_blocks` |
| 6 | `test_erb_and_large_rogridnet.py` | `test_bidirectional_verified_speaker_memory_rejects_poisoning` |
| 7 | `test_erb_and_large_rogridnet.py` | `test_av_rogridnet_large_factory_train_ckpt_and_ola` |
| 8 | `test_eval_dnsmos_redimnet_regression.py` | `test_no_bare_except_anywhere_and_no_try_swallow_in_eval` |
| 9 | `test_eval_dnsmos_redimnet_regression.py` | `test_missing_onnx_paths_raise_filenotfound_not_swallowed` |
| 10 | `test_eval_dnsmos_redimnet_regression.py` | `test_real_dnsmos_p835_and_redimnet2_plus_metrics_emitted` |
| 11 | `test_multires_loss_datamodule_and_profiler.py` | `test_multires_loss_cf_avss_over_suppression_and_silent_floor` |
| 12 | `test_multires_loss_datamodule_and_profiler.py` | `test_causal_hysteresis_min_hold_frames_bridges_short_dip` |
| 13 | `test_multires_loss_datamodule_and_profiler.py` | `test_curated_datamodule_neg_npz_and_separate_val_dirs` |
| 14 | `test_multires_loss_datamodule_and_profiler.py` | `test_decoupled_weight_decay_ema_ramp_and_grad_accum` |
| 15 | `test_multires_loss_datamodule_and_profiler.py` | `test_estoi_4regime_metrics_and_hardware_profiler` |
| 16 | `test_multires_loss_datamodule_and_profiler.py` | `test_profiler_si_sdr_penalizes_all_zero_mute_estimate` |
| 17 | `test_occlusion_degradation_and_matrix.py` | `test_post_lock_occlusion_memory_freeze_causality_and_loss` |
| 18 | `test_occlusion_degradation_and_matrix.py` | `test_evaluate_post_lock_occlusion_3x3_matrix` |
| 19 | `test_onnx_export.py` | `test_streaming_step_40ms_onnx_zero_complex_and_25step_ort_rollout` |
| 20 | `test_onnx_export.py` | `test_streaming_batch_and_large_offline_real_onnx_export` |
| 21 | `test_streaming_boundary_and_amp.py` | `test_causal_subband_block_multi_chunk_state_continuity` |
| 22 | `test_streaming_boundary_and_amp.py` | `test_visual_frontend_invalid_mode_raises` |
| 23 | `test_streaming_boundary_and_amp.py` | `test_visual_frontend_causal_dual_student_mode_shapes` |
| 24 | `test_streaming_boundary_and_amp.py` | `test_infer_empty_inputs_raise_value_error` |
| 25 | `test_streaming_boundary_and_amp.py` | `test_estoi_short_signal_returns_nan_gracefully` |
| 26 | `test_streaming_boundary_and_amp.py` | `test_streaming_inference_only_weight_loading_strips_distill_head` |
| 27 | `test_streaming_boundary_and_amp.py` | `test_macs_counter_compares_streaming_vs_large` |
| 28 | `test_streaming_boundary_and_amp.py` | `test_streaming_first_frame_perturbation_zero_leakage` |
| 29 | `test_streaming_boundary_and_amp.py` | `test_stoi_16k_clean_vs_noise` |
| 30 | `test_streaming_causality_and_equivalence.py` | `test_causal_wola_perfect_reconstruction_and_step_equivalence` |
| 31 | `test_streaming_causality_and_equivalence.py` | `test_causal_visual_student_zero_future_leakage_and_step_equivalence` |
| 32 | `test_streaming_causality_and_equivalence.py` | `test_causal_pinned_speaker_memory_tri_gate_freezes_on_interferer_and_occlusion` |
| 33 | `test_streaming_causality_and_equivalence.py` | `test_streaming_model_perturbation_zero_future_leakage_and_step_40ms_equiv` |
| 34 | `test_streaming_causality_and_equivalence.py` | `test_streaming_teacher_distillation_excludes_teacher_from_deploy_params` |
| 35 | `test_tfgridnet_trainer_and_ola.py` | `test_anchored_speaker_memory_freezes_on_low_pvad` |
| 36 | `test_tfgridnet_trainer_and_ola.py` | `test_avtfgridnet_v2_train_validate_and_ola_inference` |
