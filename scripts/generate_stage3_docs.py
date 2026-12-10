"""Stage-3 v2.1 Authentic Benchmark & 3x3 Occlusion Markdown Table Renderer.

Reads verified Dual-A800 Stage-3 outputs (`stage3_v21_summary.json`) from persistent project storage
and renders a ready-to-archive Markdown report covering 4-Regime (`SQ/SS/QS/QQ`), `DNSMOSP835Scorer`,
`ReDimNet2PlusSV`, `3x3` Post-Lock Lip-Occlusion Retention (`0-2s / 2-5s / >5s`), and pure real-valued
opset-17 ONNX verification.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULT_SUMMARY = Path("/root/group-shared/voiceprint/exp/avtse_trainer/stage3_v21_summary.json")


def _fmt(v: object, nd: int = 4) -> str:
    if v is None:
        return "N/A"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def render_stage3_markdown(summary: dict) -> str:
    bl = summary["benchmark_large"]
    bs = summary["benchmark_streaming"]
    hl, ml = bl["hardware"], bl["metrics"]
    hs, ms = bs["hardware"], bs["metrics"]
    pl = bl["pool_stats"]
    ox = summary.get("onnx_streaming_step40ms_meta", {})

    lines = [
        "## 4. 阶段三洁净双卡 A800 全量实训、4-Regime、`3×3` 遮挡矩阵与 ONNX 实测结果",
        "",
        f"- **说话人严格隔离数据池（`avtse-data-engine v2.1.1`）**：训练正样本 `{pl.get('train_clean_clips')}` 条，"
        f"测试正样本 `{pl.get('val_clean_clips')}` 条，真实 `State-B` 静默/动嘴负样本 `{pl.get('silent_negative_clips')}` 条。",
        f"- **选中 Checkpoint**：`AVRoGridNetLarge` Epoch `{bl.get('checkpoint_meta', {}).get('epoch')}` "
        f"(`step={bl.get('checkpoint_meta', {}).get('global_step')}`)；"
        f"`CausalAVSubbandStreamNet` Epoch `{bs.get('checkpoint_meta', {}).get('epoch')}` "
        f"(`step={bs.get('checkpoint_meta', {}).get('global_step')}`)。",
        "",
        "### 4.1 四态声学分离、`DNSMOS`、`ReDimNet2-Plus` 与硬件复杂度实测总表",
        "",
        "| 指标 | `AVRoGridNetLarge` (`Large`) | `CausalAVSubbandStreamNet` (`Streaming`) | 混合输入基线 (`Mixture`) |",
        "| :--- | ---: | ---: | ---: |",
        f"| `deploy_params_m` (M) | `{_fmt(hl.get('deploy_params_m'), 4)}` | `{_fmt(hs.get('deploy_params_m'), 4)}` | — |",
        f"| `macs_g_per_sec` (GMACs/s) | `{_fmt(hl.get('macs_g_per_sec'), 4)}` | `{_fmt(hs.get('macs_g_per_sec'), 4)}` | — |",
        f"| `active_si_sdri_db` (dB) | `{_fmt(ml.get('active_si_sdri_db'), 4)}` | `{_fmt(ms.get('active_si_sdri_db'), 4)}` | `0.0000` |",
        f"| `sq_si_sdri_db` / `ss_si_sdri_db` (dB) | `{_fmt(ml.get('sq_si_sdri_db'), 4)}` / `{_fmt(ml.get('ss_si_sdri_db'), 4)}` | `{_fmt(ms.get('sq_si_sdri_db'), 4)}` / `{_fmt(ms.get('ss_si_sdri_db'), 4)}` | — |",
        f"| `silent_esr_db` (dB) / `fer` | `{_fmt(ml.get('silent_esr_db'), 4)}` / `{_fmt(ml.get('fer'), 4)}` | `{_fmt(ms.get('silent_esr_db'), 4)}` / `{_fmt(ms.get('fer'), 4)}` | — |",
        f"| `active_stoi` / `active_estoi` | `{_fmt(ml.get('active_stoi'), 4)}` / `{_fmt(ml.get('active_estoi'), 4)}` | `{_fmt(ms.get('active_stoi'), 4)}` / `{_fmt(ms.get('active_estoi'), 4)}` | `{_fmt(ml.get('mixture_active_stoi'), 4)}` / `{_fmt(ml.get('mixture_active_estoi'), 4)}` |",
        f"| `dnsmos_sig` / `dnsmos_bak` / `dnsmos_ovrl` | `{_fmt(ml.get('dnsmos_sig'), 4)}` / `{_fmt(ml.get('dnsmos_bak'), 4)}` / `{_fmt(ml.get('dnsmos_ovrl'), 4)}` | `{_fmt(ms.get('dnsmos_sig'), 4)}` / `{_fmt(ms.get('dnsmos_bak'), 4)}` / `{_fmt(ms.get('dnsmos_ovrl'), 4)}` | `{_fmt(ml.get('mixture_dnsmos_sig'), 4)}` / `{_fmt(ml.get('mixture_dnsmos_bak'), 4)}` / `{_fmt(ml.get('mixture_dnsmos_ovrl'), 4)}` |",
        f"| `dnsmos_p808` | `{_fmt(ml.get('dnsmos_p808'), 4)}` | `{_fmt(ms.get('dnsmos_p808'), 4)}` | `{_fmt(ml.get('mixture_dnsmos_p808'), 4)}` |",
        f"| `redimnet_sim_cos` | `{_fmt(ml.get('redimnet_sim_cos'), 4)}` | `{_fmt(ms.get('redimnet_sim_cos'), 4)}` | `{_fmt(ml.get('mixture_redimnet_sim_cos'), 4)}` |",
        f"| `causality_perturbation_max_err` | `N/A` | `{_fmt(hs.get('causality_perturbation_max_err'), 8)}` | — |",
        f"| `streaming_step_equiv_max_err` | `N/A` | `{hs.get('streaming_step_equiv_max_err')}` | — |",
        "",
        "### 4.2 `3×3` 锁定后唇部遮挡分段保持率实测表（`0_2s / 2_5s / gt_5s`）",
        "",
        "| 模型 | 遮挡模式 | `0_2s` ΔSI-SDRi / 保持率 | `2_5s` ΔSI-SDRi / 保持率 | `gt_5s` ΔSI-SDRi / 保持率 |",
        "| :--- | :--- | ---: | ---: | ---: |",
    ]

    for m_label, b_obj in (("AVRoGridNetLarge", bl), ("CausalAVSubbandStreamNet", bs)):
        occ = (b_obj.get("occlusion_3x3_benchmark") or {}).get("matrix_3x3", {})
        for ot in ("full_occlusion", "half_occlusion", "turn_away"):
            cells = []
            for bk in ("0_2s", "2_5s", "gt_5s"):
                cell = occ.get(ot, {}).get(bk, {})
                cells.append(f"`{_fmt(cell.get('delta_si_sdri_db'), 3)} dB` (`{_fmt(cell.get('si_sdri_retention_pct'), 1)}%`)")
            lines.append(f"| `{m_label}` | `{ot}` | {cells[0]} | {cells[1]} | {cells[2]} |")

    if ox:
        lines.extend(
            [
                "",
                "### 4.3 流式 `opset 17` 纯实数 ONNX 导出与 25 步 ORT 等价性核验",
                "",
                f"- 导出模式：`{ox.get('mode')}`，`opset_version = {ox.get('opset_version')}`，"
                f"`zero_complex_tensors = {ox.get('zero_complex_tensors')}`，`zero_dft_ops = {ox.get('zero_dft_ops')}`，"
                f"25 步自回归最大绝对波形误差 `ort_max_abs_wav_err = {ox.get('ort_max_abs_wav_err')}`。",
            ]
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Render Stage-3 v2.1 Markdown summary report")
    ap.add_argument("--summary-json", default=str(DEFAULT_SUMMARY))
    ap.add_argument("--out-md", default=None)
    args = ap.parse_args()

    summary = json.loads(Path(args.summary_json).read_text(encoding="utf-8"))
    md = render_stage3_markdown(summary)
    if args.out_md:
        Path(args.out_md).write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
