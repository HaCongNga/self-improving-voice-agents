#!/bin/bash
# Serve one agent model for tau-Voice on vLLM 0.22.1 (OpenAI-compatible, local only).
# usage: MODEL_PATH=/path/to/weights serve_model.sh NAME GPUS PORT
#   NAME: gemma31 | gemma31fp4 | gemma26fp4 | qwen9     GPUS: e.g. 0
# Every model gets the same settings: bf16, 32k context, KV cache KV_GIB (default 4 GiB),
# 16 sequences, eager mode, text only, prefix caching on. Only each model's own tool parser
# and chat template differ. Three settings matter for voice and are explained in RESULTS.md:
#   - no --reasoning-parser: with thinking off, vLLM 0.22.1's Gemma 4 reasoning parser makes
#     some streamed tool calls arrive as plain text (the agent would read them aloud);
#   - --enable-prefix-caching: vLLM turns it off by default for hybrid models such as
#     Qwen3.5, and then every turn re-reads the whole prompt;
#   - Qwen: qwen3.5-9b.midsystem.patch applied to its chat template, so the system note
#     LiveKit adds mid-call is rendered instead of rejected.
set -euo pipefail
NAME=$1; GPUS=$2; PORT=$3
HERE=$(cd "$(dirname "$0")" && pwd)
M=${MODEL_PATH:?set MODEL_PATH to the model weights}
export CUDA_VISIBLE_DEVICES=$GPUS
case $NAME in
  gemma31)    S=gemma-4-31b-it-bf16;      X=(--tool-call-parser gemma4) ;;
  gemma31fp4) S=gemma-4-31b-it-nvfp4;     X=(--tool-call-parser gemma4) ;;   # NVIDIA ModelOpt NVFP4
  gemma26fp4) S=gemma-4-26b-a4b-it-nvfp4; X=(--tool-call-parser gemma4) ;;
  qwen9)      S=qwen3.5-9b-bf16;          X=(--tool-call-parser qwen3_coder --chat-template "${QWEN_TEMPLATE:?set QWEN_TEMPLATE to the patched template}") ;;
  *) echo "unknown model $NAME"; exit 2 ;;
esac
# The pilot ran the Gemma models with Google's current chat template (chat_template.jinja from
# google/gemma-4-31B-it on Hugging Face; the same file serves 26B-A4B). Set GEMMA_TEMPLATE to use it.
case $NAME in gemma*) [ -n "${GEMMA_TEMPLATE:-}" ] && X+=(--chat-template "$GEMMA_TEMPLATE") ;; esac
exec vllm serve "$M" --served-model-name "$S" --host 127.0.0.1 --port "$PORT" \
  --dtype bfloat16 --max-model-len 32768 --max-num-seqs 16 \
  --gpu-memory-utilization 0.03 --kv-cache-memory-bytes $(( ${KV_GIB:-4} * 1073741824 )) \
  --enforce-eager --language-model-only --enable-auto-tool-choice --enable-prefix-caching \
  --disable-uvicorn-access-log "${X[@]}"
