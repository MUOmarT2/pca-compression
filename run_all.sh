#!/bin/bash
# Runs the whole project in order, inside the project's own Conda environment.
# Usage:  bash run_all.sh        (logs go to logs/)
set -e
cd "$(dirname "$0")"
export HF_HOME="$PWD/hf_cache"          # downloaded model weights stay inside the project folder
PY=./env/bin/python
mkdir -p logs
[ -f results/baseline.json ]       || $PY -u 1_finetune_baselines.py > logs/1_baselines.log 2>&1
[ -f results/exp1_spectra.csv ]    || $PY -u 2_spectra.py            > logs/2_spectra.log 2>&1
[ -f results/exp2_sweep.csv ]      || $PY -u 3_sweep.py              > logs/3_sweep.log 2>&1
$PY -u 5_sensitivity.py > logs/5_sensitivity.log 2>&1   # resumes if interrupted
$PY -u 4_recovery.py    > logs/4_recovery.log 2>&1      # resumes if interrupted
echo "all done"
