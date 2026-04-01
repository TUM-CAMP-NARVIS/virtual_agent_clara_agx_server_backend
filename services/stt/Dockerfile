# syntax=docker/dockerfile:1
# ═══════════════════════════════════════════════════════
# STT Service — RealtimeSTT with faster-whisper (GPU)
# CTranslate2 built from source for aarch64 CUDA support
# ═══════════════════════════════════════════════════════

ARG CUDA_VERSION=12.6.0
ARG UBUNTU_VERSION=22.04

# ── Build Stage: CTranslate2 with CUDA ───────────────
FROM nvidia/cuda:${CUDA_VERSION}-cudnn-devel-ubuntu${UBUNTU_VERSION} AS ct2-builder

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    python3 \
    python3-pip \
    python3-dev \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir pybind11

# Build CTranslate2 v4.4.0 with CUDA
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

# Build Python bindings (setup.py reads CTranslate2_ROOT for include/lib paths)
ENV CTranslate2_ROOT=/opt/ctranslate2
RUN cd /build/ct2/python && \
    pip3 wheel . --no-deps -w /build/ct2-wheel

# ── Runtime Stage ─────────────────────────────────────
# Use cudnn-runtime for cuDNN 9 (needed by JetPack PyTorch)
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
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CTranslate2 from our CUDA-enabled build
COPY --from=ct2-builder /opt/ctranslate2 /opt/ctranslate2
COPY --from=ct2-builder /build/ct2-wheel /tmp/ct2-wheel
ENV LD_LIBRARY_PATH="/opt/ctranslate2/lib:${LD_LIBRARY_PATH}"
ENV CMAKE_PREFIX_PATH="/opt/ctranslate2:${CMAKE_PREFIX_PATH}"
RUN pip3 install --no-cache-dir /tmp/ct2-wheel/*.whl && rm -rf /tmp/ct2-wheel

# Install PyTorch (for Silero VAD) — use NVIDIA JetPack wheel for SM 7.5 support
RUN pip3 install --no-cache-dir "numpy<2.0.0" && \
    pip3 install --no-cache-dir --no-deps \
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
