#!/usr/bin/env bash
# Start or stop the self-hosted demo stack. Each part runs in the background with a log
# and a pid file in selfhost/logs/.
#   selfhost/run_stack.sh start   # speech servers, LiveKit server, agent worker, web phone
#   selfhost/run_stack.sh stop
#   selfhost/run_stack.sh status
set -uo pipefail
cd "$(dirname "$0")/.."
L=selfhost/logs
mkdir -p $L

alive() { [ -f "$L/$1.pid" ] && kill -0 "$(cat "$L/$1.pid")" 2>/dev/null; }

case "${1:-status}" in
  start)
    # Whisper large-v3-turbo, int8: same errors as large-v3 on our clips, 1.5x faster, 1.3 GB
    alive stt-turbo || NAME=stt-turbo STT_MODEL_ID=large-v3-turbo STT_COMPUTE=int8_float16 STT_PORT=8303 \
      selfhost/run_speech.sh stt
    alive tts || selfhost/run_speech.sh tts
    if ! alive livekit; then
      setsid nohup selfhost/bin/livekit-server --config selfhost/livekit.yaml > $L/livekit.log 2>&1 < /dev/null &
      echo $! > $L/livekit.pid; echo "livekit started, pid $(cat $L/livekit.pid)"
    fi
    if ! alive agent; then
      setsid nohup .venv/bin/python main.py dev > $L/agent.log 2>&1 < /dev/null &
      echo $! > $L/agent.pid; echo "agent started, pid $(cat $L/agent.pid)"
    fi
    # browser page for laptops: audio over one WebSocket port (8090), see selfhost/web_phone.py
    if ! alive web_phone; then
      setsid nohup .venv/bin/python selfhost/web_phone.py > $L/web_phone.log 2>&1 < /dev/null &
      echo $! > $L/web_phone.pid; echo "web_phone started, pid $(cat $L/web_phone.pid)"
    fi ;;
  stop)
    for p in web_phone agent livekit tts stt-turbo stt; do
      if alive $p; then kill "$(cat $L/$p.pid)" && echo "$p stopped"; fi
    done ;;
  status)
    for p in stt-turbo stt tts livekit agent web_phone; do
      if alive $p; then echo "$p running, pid $(cat $L/$p.pid)"; else echo "$p not running"; fi
    done ;;
esac
