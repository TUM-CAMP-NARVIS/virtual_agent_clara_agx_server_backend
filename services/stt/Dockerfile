# syntax=docker/dockerfile:1
# ═══════════════════════════════════════════════════════
# STT Service — RealtimeSTT with faster-whisper (GPU)
# CTranslate2 handles GPU inference, PyTorch CPU for VAD
# ═══════════════════════════════════════════════════════

ARG CUDA_VERSION=12.6.0
ARG UBUNTU_VERSION=22.04

FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu${UBUNTU_VERSION}

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-dev \
    build-essential \
    portaudio19-dev \
    libsndfile1 \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install PyTorch CPU-only (used only for Silero VAD, lightweight)
# aarch64 CUDA PyTorch wheels are not available from standard index
RUN pip3 install --no-cache-dir \
    torch==2.3.0 \
    torchaudio==2.3.0 \
    --index-url https://download.pytorch.org/whl/cpu

# Install CTranslate2 — aarch64 wheel from PyPI includes CUDA support
# via dynamic linking to container's CUDA libraries.
# Pin <4.5.0 for cuDNN 8 compatibility.
RUN pip3 install --no-cache-dir \
    "ctranslate2>=4.0.0,<4.5.0"

# Install faster-whisper and other STT dependencies
RUN pip3 install --no-cache-dir \
    "faster-whisper==1.1.0" \
    "PyAudio==0.2.14" \
    "webrtcvad-wheels==2.0.14" \
    "halo==0.0.31" \
    "scipy>=1.14.0" \
    "websockets>=14.1" \
    "websocket-client>=1.8.0" \
    "openwakeword>=0.4.0" \
    "numpy<2.0.0" \
    "soundfile>=0.13.0" \
    "tqdm>=4.66.0"

# Copy RealtimeSTT library and server (build context is ../sources)
COPY RealtimeSTT-docker/RealtimeSTT /app/RealtimeSTT
COPY RealtimeSTT-docker/RealtimeSTT_server /app/RealtimeSTT_server

ENV PYTHONPATH="/app:${PYTHONPATH}"

# Create launch script inline (launch.sh is outside the build context)
COPY <<'EOF' /app/launch.sh
#!/bin/bash
set -e

STT_MODEL="${STT_MODEL:-large-v2}"
STT_REALTIME_MODEL="${STT_REALTIME_MODEL:-tiny.en}"
STT_LANGUAGE="${STT_LANGUAGE:-en}"
STT_CONTROL_PORT="${STT_CONTROL_PORT:-8011}"
STT_DATA_PORT="${STT_DATA_PORT:-8012}"

echo "Starting STT server..."
echo "  Model: ${STT_MODEL}"
echo "  Realtime model: ${STT_REALTIME_MODEL}"
echo "  Language: ${STT_LANGUAGE}"
echo "  Control port: ${STT_CONTROL_PORT}"
echo "  Data port: ${STT_DATA_PORT}"

exec python3 /app/RealtimeSTT_server/stt_server.py \
    -m "${STT_MODEL}" \
    -r "${STT_REALTIME_MODEL}" \
    -l "${STT_LANGUAGE}" \
    -c "${STT_CONTROL_PORT}" \
    -d "${STT_DATA_PORT}"
EOF
RUN chmod +x /app/launch.sh

# Whisper models are cached in this volume
VOLUME /root/.cache

EXPOSE 8011 8012

ENTRYPOINT ["/app/launch.sh"]
