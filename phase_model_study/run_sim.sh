#!/usr/bin/env bash
# Simulation experiments. Run from phase_model_study/:  bash run_sim.sh
set -euo pipefail
cd "$(dirname "$0")"
[ -d .venv ] && source .venv/bin/activate
export MPLBACKEND=Agg

echo ">> theory and estimator check (must end with 'monotonic: True')"
python -m experiments.check_theory

echo ">> Experiment 1: paper world vs physical world, with rescue sweep"
python -m experiments.exp1_paper_vs_physical --sweep

echo ">> Experiment 2: moving/static ratio sweep"
python -m experiments.exp2_amplitude_ratio

echo ">> Experiment 3: human/interference split vs penalty ratio"
python -m experiments.exp3_penalty_split

echo ">> done. Outputs are in results/ and figures/"
