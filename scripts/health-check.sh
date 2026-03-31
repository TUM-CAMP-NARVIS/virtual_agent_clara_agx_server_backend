#!/bin/bash

# Load config from .env
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ENV_FILE="${SCRIPT_DIR}/../.env"

if [ -f "$ENV_FILE" ]; then
    export $(grep -v '^#' "$ENV_FILE" | grep -v '^\s*$' | xargs)
fi

STT_CONTROL_PORT="${STT_CONTROL_PORT:-8011}"
LLM_PORT="${LLM_PORT:-13333}"
TTS_PORT="${TTS_PORT:-8880}"

echo "Checking VA Pipeline services..."
echo ""

# Check STT
printf "  STT (port %s): " "$STT_CONTROL_PORT"
if python3 -c "
import websocket
try:
    ws = websocket.create_connection('ws://localhost:${STT_CONTROL_PORT}', timeout=5)
    ws.close()
    print('OK')
except Exception as e:
    print(f'FAIL ({e})')
" 2>/dev/null; then true; else echo "FAIL (python3/websocket not available, try: curl)"; fi

# Check LLM
printf "  LLM (port %s): " "$LLM_PORT"
if curl -sf "http://localhost:${LLM_PORT}/health" > /dev/null 2>&1; then
    echo "OK"
else
    echo "FAIL"
fi

# Check TTS
printf "  TTS (port %s): " "$TTS_PORT"
if curl -sf "http://localhost:${TTS_PORT}/docs" > /dev/null 2>&1; then
    echo "OK"
else
    echo "FAIL"
fi

echo ""
echo "Docker container status:"
docker ps --filter "name=va-" --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}"
