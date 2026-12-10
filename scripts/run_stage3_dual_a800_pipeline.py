"""End-to-End Dual-A800 Stage-3 Orchestrator (v2.1.0 Natural-Reverb Curation + Training + 4-Regime/3x3-Occlusion/ONNX):
1. 6-Worker Parallel Cold-Storage AVSpeech Curation (speaker-disjoint train -> avspeech_train; test -> avspeech_test)
   using persistent project staging under /root/group-shared/voiceprint/work/ (strictly inside project workspace).
2. Simultaneous Dual-A800 Real Training:
   - GPU 0: AVRoGridNetLarge (Offline SOTA, configs/large_a800.yaml)
   - GPU 1: CausalAVSubbandStreamNet (Causal 50ms Streaming SOTA + AV-HuBERT Large Distillation, configs/streaming_a800.yaml)
3. Full Reproducible Held-Out Benchmark (SQ/SS/QS/QQ + 3x3 Post-Lock Occlusion + DNSMOS/ReDimNet2 + Latency/RTF/Causality)
   + Pure Real-Valued Opset-17 ONNX Export & 25-Step ORT Verification.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import time

CURATED_ROOT = Path("/root/group-shared/voiceprint/data/multimodal/multimodal/audio-visual/derived/avtse_curated_v2")
TRAIN_OUT = str(CURATED_ROOT / "avspeech_train")
TEST_OUT = str(CURATED_ROOT / "avspeech_test")
EXP_ROOT = Path("/root/group-shared/voiceprint/exp/avtse_trainer")
WORK_ROOT = Path("/root/group-shared/voiceprint/work/avtse_trainer")
ENGINE_STAGE_ROOT = Path("/root/group-shared/voiceprint/work/avtse_engine_staging")
BIN_DIR = Path("/root/miniforge3/envs/avtse-data-engine/bin")
BENCH_BIN = str(BIN_DIR / "avtse-benchmark")
TRAIN_BIN = str(BIN_DIR / "avtse-train")
ONNX_BIN = str(BIN_DIR / "avtse-export-onnx")


class _SlicedAdapter:
    def __init__(self, base, start: int, end: int) -> None:
        self.base = base
        self.start = start
        self.end = end

    def list_items(self, max_items=None):
        all_it = self.base.list_items(max_items=self.end)
        return all_it[self.start : self.end]

    def __getattr__(self, name: str):
        return getattr(self.base, name)


def _curate_one(task: tuple[str, int, int, str, str, int]) -> dict:
    vol, st, ed, out_dir, label, gpu_id = task
    tmp_d = WORK_ROOT / "scratch" / label
    stage_d = ENGINE_STAGE_ROOT / label
    tmp_d.mkdir(parents=True, exist_ok=True)
    stage_d.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(tmp_d)

    from avtse_curator.config import load_config
    from avtse_curator.pipeline.curator_worker import build_corpus_adapter, run_adapter_curation

    ovs = [f"paths.shm_staging_dir={stage_d}", "paths.min_shm_free_mb=1024"]
    cfg = load_config(overrides=ovs)
    ad = build_corpus_adapter(cfg, corpus_type="avspeech_conformed", corpus_name="avspeech", volume_label=vol)
    sliced = _SlicedAdapter(ad, st, ed)
    return run_adapter_curation(
        cfg,
        sliced,
        shard_label=label,
        max_clips=(ed - st),
        out_dir=out_dir,
        device_id=gpu_id,
        save_curated_assets=True,
        skip_if_done=True,
    )


def _run_cmd(cmd: list[str], env: dict[str, str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as fh:
        proc = subprocess.Popen(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT)
        return proc.wait()


def main() -> int:
    t0 = time.perf_counter()
    EXP_ROOT.mkdir(parents=True, exist_ok=True)
    (WORK_ROOT / "scratch").mkdir(parents=True, exist_ok=True)
    ENGINE_STAGE_ROOT.mkdir(parents=True, exist_ok=True)

    tasks = [
        ("train-00-01", 0, 150, TRAIN_OUT, "train_v21_00_p0", 0),
        ("train-00-01", 150, 300, TRAIN_OUT, "train_v21_00_p1", 1),
        ("train-04-05", 0, 150, TRAIN_OUT, "train_v21_04_p0", 0),
        ("train-06-07", 0, 150, TRAIN_OUT, "train_v21_06_p0", 1),
        ("test-00-07", 0, 120, TEST_OUT, "test_v21_00_p0", 0),
        ("test-08-0f", 0, 120, TEST_OUT, "test_v21_08_p0", 1),
    ]
    print("[Stage3] Launching 6-worker Dual-A800 AVSpeech v2.1.0 Curation...", flush=True)
    ctx = mp.get_context("spawn")
    with cf.ProcessPoolExecutor(max_workers=6, mp_context=ctx) as ex:
        cur_res = list(ex.map(_curate_one, tasks))

    tr_wavs = list(Path(TRAIN_OUT).rglob("*.target.wav"))
    te_wavs = list(Path(TEST_OUT).rglob("*.target.wav"))
    print(f"[Stage3] Curation done: train_clean={len(tr_wavs)}, test_clean={len(te_wavs)}", flush=True)
    if len(tr_wavs) < 20 or len(te_wavs) < 10:
        raise RuntimeError(f"Insufficient curated assets: train={len(tr_wavs)}, test={len(te_wavs)}")

    repo_dir = "/root/code/github_repos/avtse-trainer"
    tmp_g0 = WORK_ROOT / "scratch" / "gpu0"
    tmp_g1 = WORK_ROOT / "scratch" / "gpu1"
    tmp_g0.mkdir(parents=True, exist_ok=True)
    tmp_g1.mkdir(parents=True, exist_ok=True)
    env0 = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "TMPDIR": str(tmp_g0)}
    env1 = {**os.environ, "CUDA_VISIBLE_DEVICES": "1", "TMPDIR": str(tmp_g1)}

    large_cmd = [TRAIN_BIN, "--config", f"{repo_dir}/configs/large_a800.yaml"]
    stream_cmd = [TRAIN_BIN, "--config", f"{repo_dir}/configs/streaming_a800.yaml"]

    print("[Stage3] Launching Parallel Dual-A800 Training (GPU0=Large 25ep, GPU1=Streaming 30ep)...", flush=True)
    with cf.ThreadPoolExecutor(max_workers=2) as tex:
        f_l = tex.submit(_run_cmd, large_cmd, env0, EXP_ROOT / "train_large_v21_gpu0.log")
        f_s = tex.submit(_run_cmd, stream_cmd, env1, EXP_ROOT / "train_streaming_v21_gpu1.log")
        rc_l, rc_s = f_l.result(), f_s.result()
    if rc_l != 0 or rc_s != 0:
        raise RuntimeError(f"Training failed: rc_large={rc_l}, rc_streaming={rc_s}")

    print("[Stage3] Running Full Held-Out 4-Regime + 3x3 Occlusion + DNSMOS/ReDimNet2 + ONNX Benchmarks...", flush=True)
    b_large = EXP_ROOT / "benchmark_large_v21_test.json"
    b_stream = EXP_ROOT / "benchmark_streaming_v21_test.json"
    onnx_dir = EXP_ROOT / "onnx_exports"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    onnx_stream = onnx_dir / "causal_av_subband_stream_v21_step40ms.onnx"

    cmd_bl = [
        BENCH_BIN,
        "--config",
        f"{repo_dir}/configs/large_a800.yaml",
        "--checkpoint",
        str(EXP_ROOT / "av_rogridnet_large_v2_a800/best.pt"),
        "--max-batches",
        "24",
        "--occlusion-batches",
        "12",
        "--out-json",
        str(b_large),
    ]
    cmd_bs = [
        BENCH_BIN,
        "--config",
        f"{repo_dir}/configs/streaming_a800.yaml",
        "--checkpoint",
        str(EXP_ROOT / "causal_av_subband_stream_v2_a800/best.pt"),
        "--max-batches",
        "24",
        "--occlusion-batches",
        "12",
        "--out-json",
        str(b_stream),
    ]
    with cf.ThreadPoolExecutor(max_workers=2) as tex:
        rb_l = tex.submit(_run_cmd, cmd_bl, env0, EXP_ROOT / "bench_large_v21.log").result()
        rb_s = tex.submit(_run_cmd, cmd_bs, env1, EXP_ROOT / "bench_streaming_v21.log").result()
    if rb_l != 0 or rb_s != 0:
        raise RuntimeError(f"Benchmark failed: rb_large={rb_l}, rb_streaming={rb_s}")

    cmd_ox = [
        ONNX_BIN,
        "--config",
        f"{repo_dir}/configs/streaming_a800.yaml",
        "--checkpoint",
        str(EXP_ROOT / "causal_av_subband_stream_v2_a800/best.pt"),
        "--mode",
        "streaming_step_40ms",
        "--opset",
        "17",
        "--verify-steps",
        "25",
        "--out-onnx",
        str(onnx_stream),
    ]
    rc_ox = _run_cmd(cmd_ox, env1, EXP_ROOT / "export_onnx_streaming_v21.log")
    if rc_ox != 0:
        raise RuntimeError(f"ONNX export failed: rc_ox={rc_ox}")

    summary = {
        "status": "STAGE3_V21_ALL_COMPLETE",
        "elapsed_total_sec": round(time.perf_counter() - t0, 2),
        "curation_shards": cur_res,
        "train_clean_wav_count": len(tr_wavs),
        "test_clean_wav_count": len(te_wavs),
        "benchmark_large": json.loads(b_large.read_text(encoding="utf-8")),
        "benchmark_streaming": json.loads(b_stream.read_text(encoding="utf-8")),
        "onnx_streaming_step40ms_meta": json.loads(
            onnx_stream.with_suffix(".onnx.meta.json").read_text(encoding="utf-8")
        ),
    }
    (EXP_ROOT / "stage3_v21_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("[Stage3] ALL COMPLETE ->", EXP_ROOT / "stage3_v21_summary.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
