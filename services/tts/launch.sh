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
