#!/usr/bin/env bash
# Start the open-source speech servers in the background.
#   selfhost/run_speech.sh stt   # Whisper on a GPU (STT_GPU, default 5), port 8301
#   selfhost/run_speech.sh tts   # Kokoro + MMS on CPU, port 8302
#   STT_MODEL_ID=large-v3-turbo STT_PORT=8303 NAME=stt-turbo selfhost/run_speech.sh stt
# Stop one with: kill $(cat selfhost/logs/<name>.pid)
set -euo pipefail
cd "$(dirname "$0")/.."
role=$1
name=${NAME:-$role}
mkdir -p selfhost/logs
SITE=$(selfhost/.venv/bin/python -c "import site; print(site.getsitepackages()[0])")
# model cache: keep HF_HUB_CACHE if set; this machine keeps it on /mnt
[ -z "${HF_HUB_CACHE:-}" ] && [ -d /mnt/hf-cache/hub ] && export HF_HUB_CACHE=/mnt/hf-cache/hub
if [ "$role" = stt ]; then
  export CUDA_VISIBLE_DEVICES=${STT_GPU:-5}
  export LD_LIBRARY_PATH="$SITE/nvidia/cublas/lib:$SITE/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}"
  port=${STT_PORT:-8301}
  extra=(--stt-model "${STT_MODEL_ID:-Systran/faster-whisper-large-v3}" --stt-compute "${STT_COMPUTE:-float16}")
else
  export CUDA_VISIBLE_DEVICES=
  port=8302
  extra=(--threads "${TTS_THREADS:-24}")
fi
setsid nohup selfhost/.venv/bin/python selfhost/speech_server.py "$role" --port $port "${extra[@]}" \
  > "selfhost/logs/$name.log" 2>&1 < /dev/null &
echo $! > "selfhost/logs/$name.pid"
echo "$name started, pid $(cat selfhost/logs/$name.pid), log selfhost/logs/$name.log"
