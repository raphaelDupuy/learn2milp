#!/usr/bin/env bash
#
# The final measure on the set cover test instances (500 rows, seeds
# 81..100, SCIP seeds 0, 1, 2), once, in one session: relpscost and
# mlp32_v5 (the model chosen on the validation instances) interleaved, then
# mlp32 again.
#
# Usage, from the repository root:
#   experiments/sc500/run_test_final.sh [BUILD_DIR]
#
# Writes experiments/sc500/results/test_final_{mlp32_v5,mlp32}.csv and
# appends every finished run to data/logs/sc500_test_final.log.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BUILD_DIR="${1:-$ROOT/cmake-build-release}"
RESULTS="$ROOT/experiments/sc500/results"
LOG="$ROOT/data/logs/sc500_test_final.log"
DONE=0

run() {
    local label="$1" table="$2" rules="$3" model="$4"

    "$BUILD_DIR/mis-benchmark" --instances "$ROOT/data/instances/sc500/test" --problem setcover \
        --rules "$rules" --model "$ROOT/experiments/sc500/models/$model.model" --seeds 0,1,2 \
        --output "$table" |
        awk -v label="$label" -v logfile="$LOG" -v offset="$DONE" '
        /^\[[0-9]+\/[0-9]+\]/ {
            split(substr($1, 2, length($1) - 2), r, "/")
            seed = $5; sub(/:$/, "", seed)
            status = $6; sub(/,$/, "", status)
            model = ($3 == "mislearned") ? label : $3
            printf "%d 180 %s %s %s %s %s %s %s\n", offset + r[1], strftime("%H:%M:%S"), model, $2, seed, status, $7, $9 >> logfile
            fflush(logfile) }'

    DONE=$((DONE + $(tail -n +2 "$table" | wc -l)))
}

run mlp32_v5 "$RESULTS/test_final_mlp32_v5.csv" relpscost,mislearned mlp32_v5
run mlp32 "$RESULTS/test_final_mlp32.csv" mislearned mlp32
echo "Test done"
