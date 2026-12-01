#!/usr/bin/env bash
#
# A hybrid rule on set cover: relpscost branches at the nodes of depth
# below D, and the learned rule (mlp32_v5) below (`mis-benchmark
# --fallback-depth D`). Six configurations interleaved on each instance,
# SCIP seed 0, study settings: relpscost, and the hybrid with D = 0 (the
# learned rule alone), 1 (relpscost at the root only), 2, 4 and 8.
#
# Usage, from the repository root:
#   experiments/sc500/run_fallback.sh INSTANCE_DIR NAME [BUILD_DIR]
#
# e.g. data/instances/sc500/valid valid500, or data/instances/sc_sizes/r800
# r800. Writes experiments/sc500/results/fallback/NAME/<config>.csv and
# appends every finished run to data/logs/sc500_fallback.log. A run whose
# table row exists is skipped. Do not run anything else meanwhile: the
# times are the result.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
INSTANCES="$1"
NAME="$2"
BUILD_DIR="${3:-$ROOT/cmake-build-release}"
OUTPUT="$ROOT/experiments/sc500/results/fallback/$NAME"
LOG="$ROOT/data/logs/sc500_fallback.log"
CONFIGS=(relpscost D0 D1 D2 D4 D8)

mkdir -p "$OUTPUT" "$(dirname "$LOG")"
mapfile -t instances < <(find "$INSTANCES" -maxdepth 1 -name '*.scp' | sort -V)
TOTAL=$((${#instances[@]} * ${#CONFIGS[@]}))
trap 'rm -f -- "$OUTPUT/.run.csv"; rm -rf -- "$OUTPUT/.instance"' EXIT

for instance in "${instances[@]}"; do
    name="$(basename "$instance")"
    rm -rf -- "$OUTPUT/.instance"
    mkdir -p "$OUTPUT/.instance"
    ln -s "$instance" "$OUTPUT/.instance/$name"

    for config in "${CONFIGS[@]}"; do
        table="$OUTPUT/$config.csv"

        if [[ -e "$table" ]] && grep -q "^$name," "$table"; then
            continue
        fi

        if [[ "$config" == relpscost ]]; then
            options=(--rules relpscost)
        else
            options=(--rules mislearned --model "$ROOT/experiments/sc500/models/mlp32_v5.model"
                     --fallback-depth "${config#D}")
        fi

        rm -f -- "$OUTPUT/.run.csv"
        "$BUILD_DIR/mis-benchmark" --instances "$OUTPUT/.instance" --problem setcover --seeds 0 \
            --output "$OUTPUT/.run.csv" "${options[@]}" >/dev/null

        [[ -e "$table" ]] || head -n 1 "$OUTPUT/.run.csv" >"$table"
        tail -n +2 "$OUTPUT/.run.csv" >>"$table"

        done_runs="$(cat "$OUTPUT"/*.csv | grep -vc '^instance,')"
        tail -n +2 "$OUTPUT/.run.csv" | awk -F, -v n="$done_runs" -v total="$TOTAL" \
            -v time="$(date +%H:%M:%S)" -v config="$config" -v set="$NAME" \
            '{ print n, total, time, set, config, $1, $7, $9, $11 }' >>"$LOG"
    done
done

echo "Fallback done: $NAME"
