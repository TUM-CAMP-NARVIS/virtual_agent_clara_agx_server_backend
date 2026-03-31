# ═══════════════════════════════════════════════════════
# TTS Service — Kokoro-FastAPI with PyTorch GPU
# Uses NVIDIA's aarch64 PyTorch wheel for CUDA support
# ═══════════════════════════════════════════════════════

ARG CUDA_VERSION=12.6.0
ARG UBUNTU_VERSION=22.04

FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu${UBUNTU_VERSION}

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-dev \
    python3-venv \
    espeak-ng \
    libespeak-ng1 \
    ffmpeg \
    git \
    libsndfile1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ── PyTorch Installation ─────────────────────────────
# Strategy: try PyTorch cu126 index first (may have aarch64 wheels).
# Then try NVIDIA pypi. Then fall back to CPU.
# The || chains ensure at least one succeeds.
RUN pip3 install --no-cache-dir \
    "torch>=2.1.0" \
    --index-url https://download.pytorch.org/whl/cu126 \
    || pip3 install --no-cache-dir \
    "torch>=2.1.0" \
    --extra-index-url https://pypi.nvidia.com \
    || ( echo "WARNING: PyTorch CUDA install failed, using CPU fallback" && \
         pip3 install --no-cache-dir "torch>=2.1.0" --index-url https://download.pytorch.org/whl/cpu )

# ── Kokoro-FastAPI ────────────────────────────────────
RUN git clone --depth 1 https://github.com/remsky/Kokoro-FastAPI.git /app/kokoro-fastapi

# Install Kokoro-FastAPI dependencies
RUN pip3 install --no-cache-dir \
    "fastapi>=0.115.0" \
    "uvicorn>=0.34.0" \
    "pydantic>=2.10.0" \
    "numpy>=1.26.0" \
    "scipy>=1.14.0" \
    "soundfile>=0.13.0" \
    "kokoro>=0.9.4" \
    "spacy>=3.8.0" \
    "click>=8.0.0" \
    "python-dotenv>=1.0.0" \
    "openai>=1.59.0" \
    "requests>=2.32.0" \
    "loguru>=0.7.0" \
    "pydub>=0.25.0" \
    "mutagen>=1.47.0" \
    "inflect>=7.0.0" \
    "text2num>=2.5.0" \
    "sqlalchemy>=2.0.0" \
    "aiofiles>=24.1.0"

# Download spacy model
RUN python3 -m spacy download en_core_web_sm || true

# Create launch script inline (build context is va_pipeline, not sources)
RUN cat > /app/launch.sh << 'LAUNCH_EOF'
#!/bin/bash
set -e

TTS_PORT="${TTS_PORT:-8880}"
TTS_DEFAULT_VOICE="${TTS_DEFAULT_VOICE:-af_heart}"

echo "Starting TTS server (Kokoro-FastAPI)..."
echo "  Port: ${TTS_PORT}"
echo "  Default voice: ${TTS_DEFAULT_VOICE}"

# Check if PyTorch has CUDA access
python3 -c "import torch; print(f'PyTorch {torch.__version__}, CUDA available: {torch.cuda.is_available()}')"

cd /app/kokoro-fastapi

# Set environment variables for Kokoro-FastAPI
export KOKORO_DEFAULT_VOICE="${TTS_DEFAULT_VOICE}"
export USE_GPU=true
export DEVICE="cuda"

exec uvicorn api.src.main:app \
    --host 0.0.0.0 \
    --port "${TTS_PORT}"
LAUNCH_EOF
RUN chmod +x /app/launch.sh

# Kokoro models are cached/downloaded at first run
VOLUME /root/.cache
VOLUME /app/kokoro-fastapi/api/src/voices

EXPOSE 8880

ENTRYPOINT ["/app/launch.sh"]
