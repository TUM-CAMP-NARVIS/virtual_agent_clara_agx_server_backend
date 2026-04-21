# ═══════════════════════════════════════════════════════
# TTS Service — Kokoro-FastAPI with PyTorch GPU
# Targets NVIDIA RTX PRO 6000 Blackwell (SM 10.0) via CUDA 12.8 + torch 2.8.
# For SM 7.5 (Turing) / SM 8.7 (Orin), see docs/ORIN_MIGRATION.md.
# ═══════════════════════════════════════════════════════

ARG CUDA_VERSION=12.8.0
ARG UBUNTU_VERSION=24.04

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
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /app

# ── PyTorch Installation ─────────────────────────────
# Requires numpy<2 (compiled with NumPy 1.x)
RUN pip install --no-cache-dir "numpy>=1.26.0"
RUN pip install --no-cache-dir "torch==2.8.0+cu128" "torchaudio==2.8.0+cu128" --index-url https://download.pytorch.org/whl/cu128
RUN pip install --no-cache-dir typing_extensions filelock sympy networkx jinja2

# ── Kokoro-FastAPI ────────────────────────────────────
RUN git clone --depth 1 https://github.com/remsky/Kokoro-FastAPI.git /app/kokoro-fastapi

# Install Kokoro-FastAPI (pulls kokoro, misaki, transformers, etc. from pyproject).
RUN cd /app/kokoro-fastapi && pip install --no-cache-dir .

# Pin transformers < 5.0: kokoro 0.9.4's CustomAlbert passes a 2-D attention_mask,
# and transformers >= 5.0 changed SDPA mask handling in a way that breaks warmup.
RUN pip install --no-cache-dir "transformers<5.0"

# Copy launch script (build context is va_pipeline/)
COPY services/tts/launch.sh /app/launch.sh
RUN chmod +x /app/launch.sh

# Kokoro models and voices persisted in volumes
VOLUME /root/.cache
VOLUME /app/kokoro-fastapi/api/src/voices
VOLUME /app/kokoro-fastapi/api/src/models

EXPOSE 8880

ENTRYPOINT ["/app/launch.sh"]
