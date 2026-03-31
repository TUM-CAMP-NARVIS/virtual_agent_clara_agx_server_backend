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
