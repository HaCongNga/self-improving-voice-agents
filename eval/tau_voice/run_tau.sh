#!/bin/bash
# One tau-Voice run with Maya's voice stack (Silero VAD, LiveKit turn model, Whisper, Kokoro).
# usage: run_tau.sh SAVE_NAME DOMAIN CONCURRENCY PRESET [extra tau2 args, e.g. --task-ids 0 1 2]
# env (all required):
#   AGENT_URL AGENT_MODEL   Maya's LLM (the model under test), OpenAI-compatible
#   USER_URL USER_MODEL     the simulated customer's LLM
#   JUDGE_URL JUDGE_MODEL   the LLM that grades tau's written checks (40 of 114 retail tasks use it)
# optional: TAU2_DIR (tau2-bench checkout with tau2_maya.patch applied; default ./tau2-bench),
#   TAU2_BIN (default: tau2 on PATH). STT_BASE_URL and TTS_BASE_URL come from the repo's .env.local.
# Fixed for every run: agent and customer temperature 0 (tau defaults), customer replies capped at
# 1024 tokens, thinking off on both sides, no hallucination re-runs, thinking blocks stripped from
# customer replies (TAU2_STRIP_THINKING), judge temperature 0 + JSON mode, Kokoro customer voices.
set -e
: "${AGENT_URL:?}" "${AGENT_MODEL:?}" "${USER_URL:?}" "${USER_MODEL:?}" "${JUDGE_URL:?set JUDGE_URL so tau's paid default judge is never called}" "${JUDGE_MODEL:?}"
NAME=$1; DOMAIN=$2; CONC=$3; PRESET=$4; shift 4
HERE=$(cd "$(dirname "$0")" && pwd)
export MAYA_ROOT=$(cd "$HERE/../.." && pwd)
cd "${TAU2_DIR:-$HERE/tau2-bench}"
export TAU2_TTS_PROVIDER=kokoro TAU2_STRIP_THINKING=1
export TAU2_NL_LLM="openai/$JUDGE_MODEL"
export TAU2_NL_LLM_ARGS=$(printf '{"api_base":"%s","api_key":"none","temperature":0,"response_format":{"type":"json_object"},"extra_body":{"chat_template_kwargs":{"enable_thinking":false}}}' "$JUDGE_URL")
export LLM_BASE_URL=$AGENT_URL LLM_MODEL=$AGENT_MODEL
export MAYA_DUMP_DIR=${MAYA_DUMP_DIR:-$HERE/calls/$NAME}   # per call: LiveKit debug log + chat history with per-turn latency
export AGENT_EXTRA_BODY='{"chat_template_kwargs":{"enable_thinking":false}}'
UARGS=$(printf '{"api_base":"%s","api_key":"none","temperature":0,"max_tokens":1024,"extra_body":{"chat_template_kwargs":{"enable_thinking":false}}}' "$USER_URL")
exec "${TAU2_BIN:-tau2}" run --domain "$DOMAIN" --audio-native --audio-native-provider maya \
  --speech-complexity "$PRESET" --user-llm "openai/$USER_MODEL" --user-llm-args "$UARGS" \
  --max-concurrency "$CONC" --hallucination-retries 0 --save-to "$NAME" "$@"
