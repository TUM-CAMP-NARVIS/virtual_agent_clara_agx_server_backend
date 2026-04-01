# ═══════════════════════════════════════════════════════
# TTS Service — Kokoro-FastAPI with PyTorch GPU
# Uses NVIDIA JetPack PyTorch wheel for SM 7.5 (Turing) support
# ═══════════════════════════════════════════════════════

ARG CUDA_VERSION=12.6.0
ARG UBUNTU_VERSION=22.04

# Use cudnn-runtime for cuDNN 9 (required by JetPack PyTorch wheel)
FROM nvidia/cuda:${CUDA_VERSION}-cudnn-runtime-ubuntu${UBUNTU_VERSION}

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-dev \
    python3-venv \
    build-essential \
    espeak-ng \
    libespeak-ng1 \
    ffmpeg \
    git \
    libsndfile1 \
    curl \
    libopenblas0 \
    libcusparselt0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ── PyTorch Installation ─────────────────────────────
# Use NVIDIA JetPack v6.1 wheel — supports SM 7.5 (Turing) on aarch64
# Requires numpy<2 (compiled with NumPy 1.x)
RUN pip3 install --no-cache-dir "numpy<2.0.0"
RUN pip3 install --no-cache-dir --no-deps \
    "https://developer.download.nvidia.com/compute/redist/jp/v61/pytorch/torch-2.5.0a0+872d972e41.nv24.08.17622132-cp310-cp310-linux_aarch64.whl"
RUN pip3 install --no-cache-dir typing_extensions filelock sympy networkx jinja2

# Verify PyTorch CUDA
RUN python3 -c "import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), 'Archs:', torch.cuda.get_arch_list())"

# ── Kokoro-FastAPI ────────────────────────────────────
RUN git clone --depth 1 https://github.com/remsky/Kokoro-FastAPI.git /app/kokoro-fastapi

# Install Kokoro-FastAPI deps (skip torch — already installed)
RUN cd /app/kokoro-fastapi && \
    pip3 install --no-cache-dir --no-deps . && \
    pip3 install --no-cache-dir \
    "fastapi==0.115.6" "uvicorn==0.34.0" "click>=8.0.0" \
    "pydantic==2.10.4" "pydantic-settings==2.7.0" "python-dotenv==1.0.1" \
    "sqlalchemy==2.0.27" "scipy==1.14.1" \
    "soundfile==0.13.0" "regex==2024.11.6" "aiofiles==23.2.1" \
    "tqdm==4.67.1" "requests==2.32.3" "munch==4.0.0" "tiktoken==0.8.0" \
    "loguru==0.7.3" "openai>=1.59.6" "pydub>=0.25.1" "matplotlib>=3.10.0" \
    "mutagen>=1.47.0" "psutil>=6.1.1" "espeakng-loader==0.2.4" \
    "kokoro==0.9.4" "misaki[en]==0.9.4" "spacy==3.8.5" \
    "inflect>=7.5.0" "phonemizer-fork>=3.3.2" "av>=14.2.0" "text2num>=2.5.1" \
    "en-core-web-sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"

# Copy launch script (build context is va_pipeline/)
COPY services/tts/launch.sh /app/launch.sh
RUN chmod +x /app/launch.sh

# Kokoro models and voices persisted in volumes
VOLUME /root/.cache
VOLUME /app/kokoro-fastapi/api/src/voices
VOLUME /app/kokoro-fastapi/api/src/models

EXPOSE 8880

ENTRYPOINT ["/app/launch.sh"]
