#!/usr/bin/env bash
#
# The two set cover models on the 1,000-row transfer instances (seeds 1..20,
# SCIP seed 0), interleaved instance by instance in one session: mlp32 (58
# features) and mlp32_v5 (67 features, with the first-order estimates of
# the children).
#
# Usage, from the repository root:
#   experiments/sc500/run_transfer_v5.sh [BUILD_DIR] [SESSION]
#
# Writes experiments/sc500/results/transfer1000_<model>_<SESSION>.csv
# (default SESSION: session2) and appends every finished run to
# data/logs/sc500_transfer_v5.log. A run whose table row exists is skipped.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BUILD_DIR="${1:-$ROOT/cmake-build-release}"
SESSION="${2:-session2}"
RESULTS="$ROOT/experiments/sc500/results"
LOG="$ROOT/data/logs/sc500_transfer_v5.log"
TOTAL=40

for instance in $(find "$ROOT/data/instances/sc500/transfer1000" -name '*.scp' | sort -V); do
    name="$(basename "$instance")"
    single="$RESULTS/.instance"
    rm -rf -- "$single"
    mkdir -p "$single"
    ln -s "$instance" "$single/$name"

    for model in mlp32 mlp32_v5; do
        table="$RESULTS/transfer1000_${model}_${SESSION}.csv"

        if [[ -e "$table" ]] && grep -q "^$name," "$table"; then
            continue
        fi

        rm -f -- "$RESULTS/.run.csv"
        "$BUILD_DIR/mis-benchmark" --instances "$single" --problem setcover --rules mislearned \
            --model "$ROOT/experiments/sc500/models/$model.model" --seeds 0 \
            --output "$RESULTS/.run.csv" >/dev/null

        [[ -e "$table" ]] || head -n 1 "$RESULTS/.run.csv" >"$table"
        tail -n +2 "$RESULTS/.run.csv" >>"$table"

        done_runs="$(cat "$RESULTS"/transfer1000_*_"$SESSION".csv | grep -vc '^instance,')"
        tail -n +2 "$RESULTS/.run.csv" | awk -F, -v n="$done_runs" -v total="$TOTAL" \
            -v time="$(date +%H:%M:%S)" -v model="$model" \
            '{ print n, total, time, model, $1, $6, $7, $9, $11 }' >>"$LOG"
    done
done

rm -rf -- "$RESULTS/.instance" "$RESULTS/.run.csv"
echo "Transfer done"
