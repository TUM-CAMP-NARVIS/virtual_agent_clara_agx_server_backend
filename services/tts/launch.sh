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

# Download model if not present and DOWNLOAD_MODEL is set
if [ "${DOWNLOAD_MODEL}" = "true" ] && [ ! -f "api/src/models/v1_0/kokoro-v1_0.pth" ]; then
    echo "Downloading Kokoro model..."
    python3 docker/scripts/download_model.py --output api/src/models/v1_0 || \
    python3 -c "
import os, urllib.request
os.makedirs('api/src/models/v1_0', exist_ok=True)
url = 'https://huggingface.co/hexgrad/Kokoro-82M/resolve/main/kokoro-v1_0.pth'
print(f'Downloading {url}...')
urllib.request.urlretrieve(url, 'api/src/models/v1_0/kokoro-v1_0.pth')
print('Model downloaded.')
"
fi

# Set environment variables for Kokoro-FastAPI
export KOKORO_DEFAULT_VOICE="${TTS_DEFAULT_VOICE}"
export USE_GPU=true
export DEVICE="cuda"

exec uvicorn api.src.main:app \
    --host 0.0.0.0 \
    --port "${TTS_PORT}"
