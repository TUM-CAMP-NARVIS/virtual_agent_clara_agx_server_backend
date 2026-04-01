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

# Install Kokoro-FastAPI from its pyproject.toml (excludes torch, we have ours)
RUN cd /app/kokoro-fastapi && \
    pip3 install --no-cache-dir --no-deps . && \
    pip3 install --no-cache-dir \
    "fastapi==0.115.6" "uvicorn==0.34.0" "click>=8.0.0" \
    "pydantic==2.10.4" "pydantic-settings==2.7.0" "python-dotenv==1.0.1" \
    "sqlalchemy==2.0.27" "numpy>=1.26.0" "scipy==1.14.1" \
    "soundfile==0.13.0" "regex==2024.11.6" "aiofiles==23.2.1" \
    "tqdm==4.67.1" "requests==2.32.3" "munch==4.0.0" "tiktoken==0.8.0" \
    "loguru==0.7.3" "openai>=1.59.6" "pydub>=0.25.1" "matplotlib>=3.10.0" \
    "mutagen>=1.47.0" "psutil>=6.1.1" "espeakng-loader==0.2.4" \
    "kokoro==0.9.4" "misaki[en]==0.9.4" "spacy==3.8.5" \
    "inflect>=7.5.0" "phonemizer-fork>=3.3.2" "av>=14.2.0" "text2num>=2.5.1" \
    "en-core-web-sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"

# Verify PyTorch installed correctly
RUN python3 -c "import torch; print('PyTorch installed:', torch.__version__)"

# Copy launch script (build context is va_pipeline/)
COPY services/tts/launch.sh /app/launch.sh
RUN chmod +x /app/launch.sh

# Kokoro models are cached/downloaded at first run
VOLUME /root/.cache
VOLUME /app/kokoro-fastapi/api/src/voices

EXPOSE 8880

ENTRYPOINT ["/app/launch.sh"]
