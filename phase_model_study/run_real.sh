#!/usr/bin/env bash
# Every real-data step on the OPERAnet development recordings, in order. Run from phase_model_study/:
#   bash run_real.sh                 # all steps
#   bash run_real.sh classifier      # one step: ratio | offsets | noise | export | classifier
# Needs the recordings in data/ (see data/README.md). Held-out persons Five and Seven are never used.
# The ratio step (Exp 4) uses the two antennas of the conj pipeline and overlays the Exp 2 curve, so run run_sim.sh once first.
# Window files go to $WINDOWS (default ~/research/data/operanet_windows, about 7 GB, not in git).
set -euo pipefail
cd "$(dirname "$0")"
[ -d .venv ] && source .venv/bin/activate
export MPLBACKEND=Agg

WINDOWS="${WINDOWS:-$HOME/research/data/operanet_windows}"
PEOPLE=(data/wificsi1_exp0{18,29,30,31,32,56,58,59,60}.mat)    # One, Two, Three, Six in both rooms
EMPTY=(data/wificsi1_exp0{01,19,55}.mat)                        # empty rooms
STEP="${1:-all}"

for f in "${PEOPLE[@]}" "${EMPTY[@]}"; do
    [ -e "$f" ] || { echo "missing $f (see data/README.md)"; exit 1; }
done

if [ "$STEP" = all ] || [ "$STEP" = ratio ]; then
    echo ">> Exp 4: moving/static ratio"
    python -m experiments.exp4_real_ratio "${PEOPLE[@]}" --links tx1rx1 tx1rx2 | tee results/exp4_all_people_log.txt
fi
if [ "$STEP" = all ] || [ "$STEP" = offsets ]; then
    echo ">> Exp 5 test A: do per-packet offsets cancel (tests B and C in the same log are retired)"
    python -m experiments.exp5_real_phase "${PEOPLE[@]}" | tee results/exp5_all_people_log.txt
fi
if [ "$STEP" = all ] || [ "$STEP" = noise ]; then
    echo ">> noise profile for the simulator"
    python -m experiments.noise_profile "${EMPTY[@]}" "${PEOPLE[@]}" | tee results/noise_profile_log.txt
fi
if [ "$STEP" = all ] || [ "$STEP" = export ]; then
    echo ">> export 2 s windows to $WINDOWS"
    python -m tools.export_operanet_windows "${EMPTY[@]}" "${PEOPLE[@]}" --out "$WINDOWS"
fi
if [ "$STEP" = all ] || [ "$STEP" = classifier ]; then
    echo ">> classifier baseline (identity, 5 seeds)"
    python -m benchmark.classifier --windows "$WINDOWS/manifest.csv" --method identity --pipeline conj --seeds 0 1 2 3 4
fi
echo ">> done. Outputs are in results/ and figures/"
