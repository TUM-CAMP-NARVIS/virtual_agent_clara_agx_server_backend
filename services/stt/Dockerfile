# ═══════════════════════════════════════════════════════
# STT Service — Parakeet TDT 0.6B v3 (ONNX, GPU)
# NVIDIA's Parakeet ASR with ONNX Runtime CUDA on aarch64
# ═══════════════════════════════════════════════════════

ARG CUDA_VERSION=12.6.0
ARG UBUNTU_VERSION=22.04

# Use plain Ubuntu — Parakeet runs on CPU (onnxruntime-gpu lacks SM 7.5 kernels).
# On Orin (SM 8.6+), switch to nvidia/cuda cudnn-runtime + onnxruntime-gpu.
FROM ubuntu:${UBUNTU_VERSION}

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3-pip \
    python3-dev \
    python3-venv \
    build-essential \
    ffmpeg \
    libsndfile1 \
    libopenblas0 \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /app

# Install numpy<2 first (required by JetPack PyTorch wheel)
RUN pip install --no-cache-dir "numpy<2.0.0"

# onnxruntime-gpu from Jetson AI Lab (v1.23.0) lacks SM 7.5 (Turing) kernels.
# Use CPU onnxruntime instead — Parakeet is optimized for CPU (~20x realtime).
# On Orin (SM 8.6+), switch to onnxruntime-gpu for CUDA acceleration.
RUN pip install --no-cache-dir "onnxruntime>=1.18.0"

# Install PyTorch CPU (for Silero VAD in streaming mode)
RUN pip install --no-cache-dir \
    "torch>=2.1.0" --index-url https://download.pytorch.org/whl/cpu

# Install Parakeet application dependencies
RUN pip install --no-cache-dir \
    "onnx-asr[hub]>=0.10.0" \
    "uvicorn[standard]>=0.20.0" \
    "fastapi>=0.95.0" \
    "flask>=3.0.0" \
    "openai>=1.0.0" \
    "psutil>=5.0.0" \
    "requests>=2.0.0" \
    "requests>=2.0.0"

# NOTE: torchaudio is NOT installed — the CPU wheels have ABI mismatch with
# JetPack PyTorch. Silero VAD (used by streaming mode) imports torchaudio.
# We create a torchaudio stub module instead.

# Clone Parakeet application (build context may not include it)
RUN git clone --depth 1 https://github.com/stytim/parakeet-tdt-0.6b-v3-fastapi-websocket.git /app/parakeet

# Install torchaudio (CPU, for Silero VAD streaming mode)
RUN pip install --no-cache-dir \
    "torchaudio>=2.1.0" --index-url https://download.pytorch.org/whl/cpu

# Patch streaming_vad.py to trust torch hub repo (avoid interactive prompt)
RUN sed -i "s|torch_hub_load(\"snakers4/silero-vad\", \"silero_vad\")|torch_hub_load(\"snakers4/silero-vad\", \"silero_vad\", trust_repo=True)|" \
    /app/parakeet/streaming_vad.py

# Pre-download Silero VAD model
RUN python3 -c "import torch; torch.hub.load('snakers4/silero-vad', 'silero_vad', trust_repo=True)" || true

# Model cache directory
RUN mkdir -p /app/parakeet/models

# Use FP32 model as default — INT8 quantized model's CUDA Cast kernels
# don't have SM 7.5 (Turing) support in this onnxruntime build
RUN sed -i 's|default_config = MODEL_CONFIGS\["parakeet-tdt-0.6b-v3"\]|default_config = MODEL_CONFIGS["istupakov/parakeet-tdt-0.6b-v3-onnx"]|' \
    /app/parakeet/app.py && \
    sed -i 's|model_cache\["parakeet-tdt-0.6b-v3"\] = asr_model|model_cache["istupakov/parakeet-tdt-0.6b-v3-onnx"] = asr_model|' \
    /app/parakeet/app.py && \
    sed -i 's|model_name not in MODEL_CONFIGS:|model_name not in MODEL_CONFIGS or model_name == "parakeet-tdt-0.6b-v3":|' \
    /app/parakeet/app.py && \
    sed -i 's|model_name = "parakeet-tdt-0.6b-v3"|model_name = "istupakov/parakeet-tdt-0.6b-v3-onnx"|g' \
    /app/parakeet/app.py && \
    sed -i 's|Loading default Parakeet TDT 0.6B V3 ONNX model with INT8 quantization|Loading default Parakeet TDT 0.6B V3 ONNX model (FP32)|' \
    /app/parakeet/app.py

ENV HF_HOME=/app/parakeet/models
ENV HF_HUB_CACHE=/app/parakeet/models
ENV HF_HUB_DISABLE_SYMLINKS_WARNING=true
ENV PYTHONUNBUFFERED=1
# Trust torch hub repos without interactive prompt
ENV TORCH_HUB_FORCE_RELOAD=0

VOLUME /app/parakeet/models

EXPOSE 5092

HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:5092/health')" || exit 1

WORKDIR /app/parakeet
CMD ["python3", "app.py"]
