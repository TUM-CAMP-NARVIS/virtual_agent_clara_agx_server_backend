#!/bin/bash
set -e

# Load config from .env
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ENV_FILE="${SCRIPT_DIR}/../.env"

if [ -f "$ENV_FILE" ]; then
    export $(grep -v '^#' "$ENV_FILE" | grep -v '^\s*$' | xargs)
fi

MODELS_DIR="${MODELS_DIR:-./models}"
LLM_MODEL="${LLM_MODEL:-Qwen3.5-4B-Q4_K_M.gguf}"
LLM_MMPROJ="${LLM_MMPROJ:-mmproj-F16.gguf}"

# Map model name to HuggingFace URL
get_model_url() {
    local model="$1"
    case "$model" in
        Qwen3.5-9B-Q4_K_M.gguf)
            echo "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/main/Qwen3.5-9B-Q4_K_M.gguf";;
        Qwen3.5-4B-Q4_K_M.gguf)
            echo "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_K_M.gguf";;
        Qwen3.5-2B-Q4_K_M.gguf)
            echo "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf";;
        Qwen3.5-0.8B-Q4_K_M.gguf)
            echo "https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_K_M.gguf";;
        *) echo ""; return 1;;
    esac
}

get_mmproj_url() {
    local model="$1"
    local base="${model%%-Q4_K_M.gguf}"
    echo "https://huggingface.co/unsloth/${base}-GGUF/resolve/main/mmproj-F16.gguf"
}

mkdir -p "${MODELS_DIR}/llm"

# Download LLM model
MODEL_PATH="${MODELS_DIR}/llm/${LLM_MODEL}"
if [ -f "$MODEL_PATH" ]; then
    echo "Model already exists: ${MODEL_PATH}"
else
    MODEL_URL=$(get_model_url "$LLM_MODEL")
    if [ -z "$MODEL_URL" ]; then
        echo "ERROR: Unknown model '${LLM_MODEL}'. Supported models:"
        echo "  Qwen3.5-9B-Q4_K_M.gguf"
        echo "  Qwen3.5-4B-Q4_K_M.gguf"
        echo "  Qwen3.5-2B-Q4_K_M.gguf"
        echo "  Qwen3.5-0.8B-Q4_K_M.gguf"
        exit 1
    fi
    echo "Downloading ${LLM_MODEL}..."
    curl -L --progress-bar -o "$MODEL_PATH" "$MODEL_URL"
fi

# Download multimodal projection file
MMPROJ_PATH="${MODELS_DIR}/llm/${LLM_MMPROJ}"
if [ -f "$MMPROJ_PATH" ]; then
    echo "Multimodal projection already exists: ${MMPROJ_PATH}"
else
    MMPROJ_URL=$(get_mmproj_url "$LLM_MODEL")
    echo "Downloading ${LLM_MMPROJ}..."
    curl -L --progress-bar -o "$MMPROJ_PATH" "$MMPROJ_URL"
fi

echo ""
echo "Models ready in ${MODELS_DIR}/llm/"
ls -lh "${MODELS_DIR}/llm/"
