#!/usr/bin/env bash
# ==============================================================================
# Idempotent Environment Setup for avtse-trainer
# Shares the verified CUDA 12.8 + ORT-GPU Conda environment `avtse-data-engine`
# (which already includes PyTorch 2.10+cu128, avtse-data-engine, InsightFace,
# Pyroomacoustics, PyAV, and ONNXRuntime-GPU) and installs `avtse-trainer`.
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ENGINE_REPO="${DATA_ENGINE_REPO:-/root/code/github_repos/avtse-data-engine}"
CONDA_ROOT="${CONDA_ROOT:-/root/miniforge3}"
ENV_NAME="${ENV_NAME:-avtse-data-engine}"
ENV_DIR="${CONDA_ROOT}/envs/${ENV_NAME}"

if [[ ! -d "${ENV_DIR}" ]]; then
  if [[ -f "${DATA_ENGINE_REPO}/env/setup_env.sh" ]]; then
    echo "[1/3] Bootstrapping base Conda environment '${ENV_NAME}' via avtse-data-engine..."
    ENV_NAME="${ENV_NAME}" bash "${DATA_ENGINE_REPO}/env/setup_env.sh"
  else
    echo "[ERROR] Conda environment ${ENV_DIR} not found. Run avtse-data-engine/env/setup_env.sh first." >&2
    exit 1
  fi
else
  echo "[1/3] Reusing verified GPU Conda environment '${ENV_NAME}' at ${ENV_DIR}"
fi

PIP_BIN="${ENV_DIR}/bin/pip"
PY_BIN="${ENV_DIR}/bin/python"

if [[ -d "${DATA_ENGINE_REPO}" ]]; then
  echo "[2/3] Ensuring sibling avtse-data-engine is up-to-date in editable mode..."
  "${PIP_BIN}" install --no-deps --no-build-isolation -e "${DATA_ENGINE_REPO}"
fi

echo "[3/3] Installing avtse-trainer in editable mode (--no-deps) & verifying imports..."
"${PIP_BIN}" install --no-deps --no-build-isolation -e "${REPO_ROOT}"

"${PY_BIN}" - <<'PY'
import torch
import avtse_curator
import avtse_trainer

print("=== avtse-trainer Environment Ready ===")
print(f"PyTorch          : {torch.__version__} (CUDA={torch.cuda.is_available()}, GPUs={torch.cuda.device_count()})")
print(f"avtse_data_engine: {avtse_curator.__version__}")
print(f"avtse_trainer    : {avtse_trainer.__version__}")
PY
