# syntax=docker/dockerfile:1
# ═══════════════════════════════════════════════════════
# STT Service — RealtimeSTT with faster-whisper (GPU)
# CTranslate2 C++ built from source for CUDA, Python from pip
# ═══════════════════════════════════════════════════════

ARG CUDA_VERSION=12.6.0
ARG UBUNTU_VERSION=22.04

# ── Build Stage: CTranslate2 C++ library with CUDA ───
FROM nvidia/cuda:${CUDA_VERSION}-cudnn-devel-ubuntu${UBUNTU_VERSION} AS ct2-builder

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    && rm -rf /var/lib/apt/lists/*

# Build only the C++ library (no Python bindings)
RUN git clone --depth 1 --recurse-submodules --branch v4.4.0 https://github.com/OpenNMT/CTranslate2.git /build/ct2
WORKDIR /build/ct2
RUN mkdir build && cd build && \
    cmake .. \
      -DCMAKE_BUILD_TYPE=Release \
      -DWITH_CUDA=ON \
      -DWITH_CUDNN=ON \
      -DWITH_MKL=OFF \
      -DOPENMP_RUNTIME=COMP \
      -DWITH_OPENBLAS=OFF \
      -DCMAKE_INSTALL_PREFIX=/opt/ctranslate2 && \
    make -j$(nproc) && \
    make install

# ── Runtime Stage ─────────────────────────────────────
FROM nvidia/cuda:${CUDA_VERSION}-cudnn-runtime-ubuntu${UBUNTU_VERSION}

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-dev \
    build-essential \
    portaudio19-dev \
    libsndfile1 \
    libopenblas0 \
    libcusparselt0 \
    cuda-cupti-12-6 \
    libgomp1 \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CTranslate2 Python package from pip (CPU wheel for aarch64)
# Then overlay with our CUDA-built C++ libraries
RUN pip3 install --no-cache-dir "numpy<2.0.0" "ctranslate2==4.4.0"

# Copy CUDA-built CTranslate2 libraries over the CPU ones
COPY --from=ct2-builder /opt/ctranslate2/lib/*.so* /usr/local/lib/
RUN ldconfig

# Install PyTorch — use NVIDIA JetPack wheel for SM 7.5 (Turing) support
RUN pip3 install --no-cache-dir --no-deps \
    "https://developer.download.nvidia.com/compute/redist/jp/v61/pytorch/torch-2.5.0a0+872d972e41.nv24.08.17622132-cp310-cp310-linux_aarch64.whl" && \
    pip3 install --no-cache-dir typing_extensions filelock sympy networkx jinja2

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
    "soundfile>=0.13.0" \
    "tqdm>=4.66.0"

# pvporcupine doesn't support aarch64 — create a stub module
# (only needed for optional wake word detection, not used in our config)
RUN mkdir -p /usr/local/lib/python3.10/dist-packages/pvporcupine && \
    printf 'class Porcupine:\n    def __init__(self, *args, **kwargs): raise NotImplementedError("pvporcupine stub")\ndef create(*args, **kwargs): raise NotImplementedError("pvporcupine stub")\n' \
    > /usr/local/lib/python3.10/dist-packages/pvporcupine/__init__.py

# Copy RealtimeSTT library and server (build context is ../sources)
COPY RealtimeSTT-docker/RealtimeSTT /app/RealtimeSTT
COPY RealtimeSTT-docker/RealtimeSTT_server /app/RealtimeSTT_server

ENV PYTHONPATH="/app:${PYTHONPATH}"

# Create launch script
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

VOLUME /root/.cache

EXPOSE 8011 8012

ENTRYPOINT ["/app/launch.sh"]
