#!/usr/bin/env bash
# Real-data experiments on OPERAnet recordings. Run from phase_model_study/:
#   bash run_real.sh data/wificsi1_exp002.mat data/wificsi1_exp003.mat data/wificsi1_exp056.mat
# Experiment 4 overlays the Experiment 2 curve, so run run_sim.sh once first.
set -euo pipefail
cd "$(dirname "$0")"
[ "$#" -ge 1 ] || { echo "usage: bash run_real.sh FILE.mat [FILE.mat ...]"; exit 1; }
[ -d .venv ] && source .venv/bin/activate
export MPLBACKEND=Agg

echo ">> Experiment 4: moving/static ratio"
python -m experiments.exp4_real_ratio "$@"

echo ">> Experiment 5: phase offset test (test A)"
python -m experiments.exp5_real_phase "$@"

echo ">> Experiment 5b: Doppler speed, Hermite-band share, slow-band rise"
python -m experiments.exp5b_diagnostics "$@"

echo ">> done. Outputs are in results/ and figures/"
