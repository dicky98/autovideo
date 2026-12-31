FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    AUTOVIDEO_HOST=0.0.0.0 \
    AUTOVIDEO_PORT=8000 \
    AUTOVIDEO_MODELS_DIR=/app/models \
    AUTOVIDEO_OUTPUTS_DIR=/app/outputs

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip python3-venv git curl ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY scripts ./scripts
COPY configs ./configs

RUN python3 -m pip install --break-system-packages --upgrade pip setuptools wheel \
    && python3 -m pip install --break-system-packages -e . \
    && python3 -m pip install --break-system-packages \
       "torch>=2.5.0" "torchvision>=0.20.0" --index-url https://download.pytorch.org/whl/cu126 \
    && python3 -m pip install --break-system-packages \
       "diffusers>=0.35.1" "transformers>=4.49.0" "accelerate>=1.3.0" \
       "ftfy>=6.2.0" "safetensors>=0.4.5" "sentencepiece>=0.2.0"

EXPOSE 8000

CMD ["uvicorn", "autovideo.app:app", "--host", "0.0.0.0", "--port", "8000"]
