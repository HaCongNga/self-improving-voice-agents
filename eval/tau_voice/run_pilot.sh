#!/bin/bash
# The pilot in RESULTS.md: retail tasks 0-19, preset "control", 4 calls at a time.
# usage: run_pilot.sh SAVE_NAME AGENT_URL AGENT_MODEL   (USER_* and JUDGE_* set as for run_tau.sh)
# The pilot used Gemma 4 31B bf16 as both customer and judge for every agent model.
HERE=$(cd "$(dirname "$0")" && pwd)
AGENT_URL=$2 AGENT_MODEL=$3 exec "$HERE/run_tau.sh" "$1" retail 4 control --task-ids $(seq 0 19)
