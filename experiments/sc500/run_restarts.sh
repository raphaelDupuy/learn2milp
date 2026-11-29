#!/usr/bin/env bash
#
# SCIP restarts on the set cover validation instances (seeds 61..80, SCIP
# seeds 0, 1, 2): relpscost and the learned rule (mlp32_v5), with the study
# settings (no restart) and with SCIP's restarts back on
# (settings/restarts.set: at the root and in the tree, as in SCIP
# default). The four configurations are interleaved instance by instance.
#
# Usage, from the repository root:
#   experiments/sc500/run_restarts.sh [BUILD_DIR]
#
# Writes experiments/sc500/results/restarts/<config>.csv and SCIP's
# statistics of every run in stats/<config>/ (with restarts, the node count
# of a run is in the statistics: the nodes column of the table counts the
# last run only), and appends every finished run to
# data/logs/sc500_restarts.log. A run whose table row exists is skipped.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BUILD_DIR="${1:-$ROOT/cmake-build-release}"
OUTPUT="$ROOT/experiments/sc500/results/restarts"
LOG="$ROOT/data/logs/sc500_restarts.log"
MODEL="$ROOT/experiments/sc500/models/mlp32_v5.model"
RESTARTS="$ROOT/experiments/sc500/settings/restarts.set"
TOTAL=240

mkdir -p "$OUTPUT/stats" "$(dirname "$LOG")"

# config rule restarts
CONFIGS=(
    "relpscost relpscost no"
    "relpscost_restarts relpscost yes"
    "learned mislearned no"
    "learned_restarts mislearned yes"
)

for instance in $(find "$ROOT/data/instances/sc500/valid" -name '*.scp' | sort); do
    name="$(basename "$instance")"
    single="$OUTPUT/.instance"
    rm -rf -- "$single"
    mkdir -p "$single"
    ln -s "$instance" "$single/$name"

    for seed in 0 1 2; do
        for entry in "${CONFIGS[@]}"; do
            read -r config rule restarts <<<"$entry"
            table="$OUTPUT/$config.csv"
            stats="$OUTPUT/stats/$config"
            mkdir -p "$stats"

            if [[ -e "$table" ]] && grep -q "^$name,[^,]*,[^,]*,[^,]*,[^,]*,$seed," "$table"; then
                continue
            fi

            rm -f -- "$stats/${name%.*}__${rule}__s$seed.stats.json"
            options=(--instances "$single" --problem setcover --rules "$rule" --seeds "$seed"
                     --statistics-dir "$stats" --output "$OUTPUT/.run.csv")
            [[ "$rule" == mislearned ]] && options+=(--model "$MODEL")
            [[ "$restarts" == yes ]] && options+=(--parameters "$RESTARTS")

            rm -f -- "$OUTPUT/.run.csv"
            "$BUILD_DIR/mis-benchmark" "${options[@]}" >/dev/null

            [[ -e "$table" ]] || head -n 1 "$OUTPUT/.run.csv" >"$table"
            tail -n +2 "$OUTPUT/.run.csv" >>"$table"

            total_nodes="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['tree']['total_nodes']['total'])" \
                "$stats/${name%.*}__${rule}__s$seed.stats.json")"
            done_runs="$(cat "$OUTPUT"/*.csv | grep -vc '^instance,')"

            tail -n +2 "$OUTPUT/.run.csv" | awk -F, -v n="$done_runs" -v total="$TOTAL" \
                -v time="$(date +%H:%M:%S)" -v config="$config" -v nodes="$total_nodes" \
                '{ print n, total, time, config, $1, $6, $7, nodes, $11 }' >>"$LOG"
        done
    done
done

rm -rf -- "$OUTPUT/.instance" "$OUTPUT/.run.csv"
echo "Restarts done: $OUTPUT"
