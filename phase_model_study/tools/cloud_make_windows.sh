#!/usr/bin/env bash
# Makes the benchmark windows on a cloud machine for .github/workflows/round1.yml, checks them,
# and writes two step outputs: windows (absolute path for the tuner) and key (changes when the
# windows or the scoring code change, so saved progress is only reused for the same run).
#   DATA_MODE=testbed    our test windows (experiments/method_testbed.py), to try the workflow
#   DATA_MODE=generator  Devika's benchmark set: comparison/sim/make_benchmark.py with GEN_ARGS,
#                        manifest at WINDOWS_IN (relative to the repo root), then the Contract v1
#                        check (benchmark/check_contract.py); a failed check stops the run
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
ROOT="$PWD"

case "${DATA_MODE:-testbed}" in
    testbed)
        (cd phase_model_study && python -m experiments.method_testbed --out "$ROOT/data_testbed" --envs 25)
        WINDOWS="$ROOT/data_testbed"
        ;;
    generator)
        set -f                                   # GEN_ARGS is split into words, never globbed
        # shellcheck disable=SC2086
        python -m comparison.sim.make_benchmark ${GEN_ARGS:-}
        set +f
        WINDOWS="$ROOT/${WINDOWS_IN:?set WINDOWS_IN to the manifest the generator writes}"
        (cd phase_model_study && python -m benchmark.check_contract --windows "$WINDOWS" --out "$ROOT/contract_check")
        ;;
    *)
        echo "DATA_MODE must be testbed or generator, not '$DATA_MODE'" >&2
        exit 1
        ;;
esac

KEY=$(cd phase_model_study && python -c 'import sys; from benchmark.cloud_round1 import data_key; print(data_key(sys.argv[1]))' "$WINDOWS")
echo "windows: $WINDOWS"
echo "key: $KEY"
if [ -n "${GITHUB_OUTPUT:-}" ]; then
    { echo "windows=$WINDOWS"; echo "key=$KEY"; } >> "$GITHUB_OUTPUT"
fi
