#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "=== AutoVideo (Wan 2.2 A14B) H100 Bootstrap ==="

if command -v nvidia-smi >/dev/null 2>&1; then
  echo "[1/5] GPU & Host Resources:"
  nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv
else
  echo "WARNING: nvidia-smi not found. Ensure NVIDIA drivers & CUDA are installed on H100." >&2
fi
free -h || true
df -h "$REPO_ROOT" || true

echo "[2/5] Setting up Python virtual environment..."
if command -v uv >/dev/null 2>&1; then
  [[ -d .venv ]] || uv venv .venv
  PY="$REPO_ROOT/.venv/bin/python"
  PIP_INSTALL=(uv pip install --python "$PY")
else
  [[ -d .venv ]] || python3 -m venv .venv
  PY="$REPO_ROOT/.venv/bin/python"
  PIP_INSTALL=("$PY" -m pip install -U)
fi

echo "[3/5] Installing PyTorch CUDA + Diffusers + AutoVideo dependencies..."
"${PIP_INSTALL[@]}" -e .
"${PIP_INSTALL[@]}" "torch>=2.5.0" "torchvision>=0.20.0" --index-url https://download.pytorch.org/whl/cu126 || \
  "${PIP_INSTALL[@]}" "torch>=2.5.0" "torchvision>=0.20.0"
"${PIP_INSTALL[@]}" "diffusers>=0.35.1" "transformers>=4.49.0" "accelerate>=1.3.0" \
  "ftfy>=6.2.0" "safetensors>=0.4.5" "sentencepiece>=0.2.0"

# Verify Wan 2.2 dual-transformer MoE pipeline classes exist; fall back to diffusers main if needed.
if ! "$PY" -c "import inspect; from diffusers import WanPipeline, WanImageToVideoPipeline; assert 'transformer_2' in inspect.signature(WanPipeline.__init__).parameters" >/dev/null 2>&1; then
  echo "Upgrading diffusers from GitHub main for Wan 2.2 MoE support..."
  "${PIP_INSTALL[@]}" "git+https://github.com/huggingface/diffusers.git"
fi

# Optional Hopper FlashAttention acceleration check (non-fatal if absent)
"$PY" -c "import flash_attn; print('flash_attn available:', flash_attn.__version__)" 2>/dev/null || \
  echo "Note: flash_attn not installed; PyTorch SDPA FlashAttention backend will be used automatically."

echo "[4/5] Checking local Wan 2.2 A14B model weights..."
T2V_IDX="$REPO_ROOT/models/Wan2.2-T2V-A14B-Diffusers/model_index.json"
I2V_IDX="$REPO_ROOT/models/Wan2.2-I2V-A14B-Diffusers/model_index.json"

if [[ ! -f "$T2V_IDX" || ! -f "$I2V_IDX" ]]; then
  if [[ -n "${AUTOVIDEO_SKIP_PULL:-}" ]]; then
    echo "AUTOVIDEO_SKIP_PULL is set; skipping Google Drive pull."
  else
    PULL_METHOD="${AUTOVIDEO_PULL_METHOD:-rclone}"
    echo "Pulling missing Wan 2.2 A14B weights from Google Drive via method=$PULL_METHOD..."
    "$PY" "$REPO_ROOT/scripts/pull_models_from_gdrive.py" \
      --method "$PULL_METHOD" \
      --rclone-remote "${AUTOVIDEO_RCLONE_REMOTE:-gdrive}"
  fi
else
  echo "Both T2V and I2V model_index.json detected; running quick size check..."
  "$PY" "$REPO_ROOT/scripts/pull_models_from_gdrive.py" --method verify-only --quick || true
fi

if [[ "${AUTOVIDEO_NO_START:-0}" == "1" ]]; then
  echo "[5/5] Bootstrap complete (AUTOVIDEO_NO_START=1)."
  exit 0
fi

HOST="${AUTOVIDEO_HOST:-0.0.0.0}"
PORT="${AUTOVIDEO_PORT:-8000}"
export AUTOVIDEO_ENGINE_MODE="${AUTOVIDEO_ENGINE_MODE:-auto}"
export AUTOVIDEO_MEMORY_MODE="${AUTOVIDEO_MEMORY_MODE:-auto}"

echo "[5/5] Launching AutoVideo FastAPI service on http://${HOST}:${PORT} ..."
exec "$REPO_ROOT/.venv/bin/uvicorn" autovideo.app:app --host "$HOST" --port "$PORT"
