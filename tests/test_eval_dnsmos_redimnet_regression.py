"""Regression tests for strict DNSMOSP835Scorer & ReDimNet2PlusSV evaluation and composite_score selection."""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from avtse_trainer.engine.profiler_and_eval import evaluate_model_full_benchmark

DNSMOS_PRIMARY = "/root/code/github_repos/DNS-Challenge/DNSMOS/DNSMOS/sig_bak_ovr.onnx"
DNSMOS_P808 = "/root/code/github_repos/DNS-Challenge/DNSMOS/DNSMOS/model_v8.onnx"
REDIMNET_ONNX = "/root/group-shared/voiceprint/annotation_v2_20261125/models_v80/redimnet2-plus-onnx/speaker/redimnet2_plus_fp32.onnx"


class _IdentitySepStub(nn.Module):
    def forward(
        self,
        mix: torch.Tensor,
        vid: torch.Tensor,
        valid_frames_25hz: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        B, T_f = vid.shape[0], vid.shape[1]
        return {
            "est_audio": 0.85 * mix,
            "pvad_prob_25hz": torch.full((B, T_f), 0.90, device=mix.device, dtype=torch.float32),
        }


def _make_1p6s_active_loader() -> list[dict[str, torch.Tensor]]:
    t = np.arange(40 * 640, dtype=np.float32) / 16000.0
    tar = (0.18 * np.sin(2.0 * np.pi * 210.0 * t) + 0.10 * np.sin(2.0 * np.pi * 420.0 * t)).astype(np.float32)
    noise = (0.03 * np.sin(2.0 * np.pi * 930.0 * t)).astype(np.float32)
    mix = tar + noise
    return [
        {
            "mixture_audio": torch.from_numpy(mix).unsqueeze(0),
            "target_audio": torch.from_numpy(tar).unsqueeze(0),
            "target_video": torch.zeros((1, 40, 112, 112, 3), dtype=torch.uint8),
            "target_pvad": torch.ones((1, 40), dtype=torch.float32),
            "valid_frames_25hz": torch.tensor([40], dtype=torch.long),
        }
    ]


def test_no_bare_except_anywhere_and_no_try_swallow_in_eval() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    for py_f in (repo_root / "src").rglob("*.py"):
        tree = ast.parse(py_f.read_text(encoding="utf-8"), filename=str(py_f))
        for node in ast.walk(tree):
            assert not (isinstance(node, ast.ExceptHandler) and node.type is None), f"Bare except in {py_f}:{node.lineno}"

    pe_file = repo_root / "src/avtse_trainer/engine/profiler_and_eval.py"
    pe_tree = ast.parse(pe_file.read_text(encoding="utf-8"))
    for node in pe_tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "evaluate_model_full_benchmark":
            try_nodes = [n for n in ast.walk(node) if isinstance(n, ast.Try)]
            assert not try_nodes, f"evaluate_model_full_benchmark must not swallow errors in try/except: {try_nodes}"


def test_missing_onnx_paths_raise_filenotfound_not_swallowed(tmp_path: Path) -> None:
    stub = _IdentitySepStub()
    loader = _make_1p6s_active_loader()
    with pytest.raises(FileNotFoundError, match="DNSMOS primary ONNX"):
        evaluate_model_full_benchmark(
            stub, loader, torch.device("cpu"), dnsmos_primary_onnx=tmp_path / "missing_dnsmos.onnx"
        )
    with pytest.raises(FileNotFoundError, match="ReDimNet2-Plus ONNX"):
        evaluate_model_full_benchmark(
            stub, loader, torch.device("cpu"), redimnet_onnx=tmp_path / "missing_redimnet.onnx"
        )


@pytest.mark.skipif(
    not (Path(DNSMOS_PRIMARY).is_file() and Path(REDIMNET_ONNX).is_file()),
    reason="Server ONNX scorers not mounted",
)
def test_real_dnsmos_p835_and_redimnet2_plus_metrics_emitted() -> None:
    stub = _IdentitySepStub()
    loader = _make_1p6s_active_loader()
    dev = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    res = evaluate_model_full_benchmark(
        stub.to(dev),
        loader,
        dev,
        dnsmos_primary_onnx=DNSMOS_PRIMARY,
        dnsmos_p808_onnx=DNSMOS_P808,
        redimnet_onnx=REDIMNET_ONNX,
    )
    for k in (
        "dnsmos_sig",
        "dnsmos_bak",
        "dnsmos_ovrl",
        "dnsmos_p808",
        "mixture_dnsmos_ovrl",
        "mixture_dnsmos_bak",
        "redimnet_sim_cos",
        "mixture_redimnet_sim_cos",
    ):
        assert k in res, f"Missing {k} in benchmark output: {res.keys()}"
        assert np.isfinite(res[k]), f"Non-finite {k}={res[k]}"
    assert 1.0 <= res["dnsmos_ovrl"] <= 5.0
    assert 1.0 <= res["dnsmos_p808"] <= 5.0
    assert res["redimnet_sim_cos"] > 0.50
