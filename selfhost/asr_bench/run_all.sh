#!/usr/bin/env bash
# ASR tests, one job after another, on one GPU (ASR_GPU, default 0). SMOKE=1 for a quick check.
set -u
cd "$(dirname "$0")/../.."
B=selfhost/.venv-bench/bin/python
F=selfhost/.venv/bin/python
SITE=$($F -c "import site; print(site.getsitepackages()[0])")
export CUDA_VISIBLE_DEVICES=${ASR_GPU:-0} PYTHONWARNINGS=ignore
fw() { LD_LIBRARY_PATH="$SITE/nvidia/cublas/lib:$SITE/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}" $F selfhost/asr_bench/worker.py "$@"; }
ow() { $B selfhost/asr_bench/worker.py "$@"; }
stamp() { TZ=Asia/Singapore date '+%H:%M:%S SGT'; }
echo "$(stamp) start"
# speed: two rounds in opposite order, because another job shared the GPU
ow openai speed r1; fw fw-fp16 speed r1; fw fw-int8 speed r1
if [ -z "${SMOKE:-}" ]; then fw fw-int8 speed r2; fw fw-fp16 speed r2; ow openai speed r2; fi
fw fw-int8 lang r1
fw fw-int8 noise r1
[ -z "${SMOKE:-}" ] && .venv/bin/python selfhost/asr_bench/vad_test.py
echo "$(stamp) all done"
