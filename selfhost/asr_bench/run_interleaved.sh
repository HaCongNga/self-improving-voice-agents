#!/usr/bin/env bash
# The three engines in one process on one GPU (ASR_GPU, default 0), clip by clip.
set -u
cd "$(dirname "$0")/../.."
# CUDA12_SITE: a site-packages folder holding nvidia/cublas and nvidia/cudnn for CUDA 12 (CTranslate2 needs them)
T=${CUDA12_SITE:?set CUDA12_SITE}
export CUDA_VISIBLE_DEVICES=${ASR_GPU:-0} LD_LIBRARY_PATH="$T/nvidia/cublas/lib:$T/nvidia/cudnn/lib"
selfhost/.venv-bench/bin/python -W ignore selfhost/asr_bench/speed_interleaved.py
