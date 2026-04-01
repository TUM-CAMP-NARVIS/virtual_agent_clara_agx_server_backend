# ═══════════════════════════════════════════════════════
# STT Service — Parakeet TDT 0.6B v3 (ONNX, GPU)
# NVIDIA's Parakeet ASR with ONNX Runtime CUDA on aarch64
# ═══════════════════════════════════════════════════════

ARG CUDA_VERSION=12.6.0
ARG UBUNTU_VERSION=22.04

FROM nvidia/cuda:${CUDA_VERSION}-cudnn-runtime-ubuntu${UBUNTU_VERSION}

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3-pip \
    python3-dev \
    build-essential \
    ffmpeg \
    libsndfile1 \
    libopenblas0 \
    libcusparselt0 \
    cuda-cupti-12-6 \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install numpy<2 first (required by JetPack PyTorch wheel)
RUN pip3 install --no-cache-dir "numpy<2.0.0"

# Install onnxruntime-gpu from NVIDIA Jetson AI Lab (aarch64 + CUDA 12.6)
RUN pip3 install --no-cache-dir \
    "https://pypi.jetson-ai-lab.io/jp6/cu126/+f/e1e/9e3dc2f4d5551/onnxruntime_gpu-1.23.0-cp310-cp310-linux_aarch64.whl" \
    || pip3 install --no-cache-dir onnxruntime-gpu --extra-index-url https://pypi.jetson-ai-lab.io/jp6/cu126/

# Install PyTorch — NVIDIA JetPack wheel for SM 7.5 (Turing) support
# Required by Silero VAD (used in streaming mode)
RUN pip3 install --no-cache-dir --no-deps \
    "https://developer.download.nvidia.com/compute/redist/jp/v61/pytorch/torch-2.5.0a0+872d972e41.nv24.08.17622132-cp310-cp310-linux_aarch64.whl" && \
    pip3 install --no-cache-dir typing_extensions filelock sympy networkx jinja2

# Install Parakeet application dependencies
RUN pip3 install --no-cache-dir \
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

# Create torchaudio stub package (ABI mismatch with JetPack PyTorch)
# Silero VAD imports torchaudio but only uses it for audio transforms
# which are not needed in the streaming pipeline (raw PCM input)
RUN mkdir -p /usr/local/lib/python3.10/dist-packages/torchaudio && \
    printf 'class Compose:\n    def __init__(self, *a, **k): pass\n    def __call__(self, x): return x\n' \
    > /usr/local/lib/python3.10/dist-packages/torchaudio/transforms.py && \
    printf 'from . import transforms\ndef load(*a, **k): raise NotImplementedError("torchaudio stub")\ndef save(*a, **k): raise NotImplementedError("torchaudio stub")\n' \
    > /usr/local/lib/python3.10/dist-packages/torchaudio/__init__.py

# Pre-download Silero VAD model
RUN python3 -c "import torch; torch.hub.load('snakers4/silero-vad', 'silero_vad')" || true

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

VOLUME /app/parakeet/models

EXPOSE 5092

HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:5092/health')" || exit 1

WORKDIR /app/parakeet
CMD ["python3", "app.py"]
