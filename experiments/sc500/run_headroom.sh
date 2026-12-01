#!/usr/bin/env bash
#
# Headroom of imitation on set cover: how many nodes the expert the models
# imitate explores, against the learned rule and relpscost. Five rules on
# each instance, SCIP seed 0, study settings:
#
#   misfullstrong           the expert of the data collection (full strong
#                           branching, with its pruning of the children)
#   misfullstrong_nocutoff  the expert without its pruning: the tree a
#                           perfect imitation of its choices would explore
#   mlp32, mlp32_v5         the learned rule
#   relpscost               SCIP's default rule
#
# Usage, from the repository root:
#   experiments/sc500/run_headroom.sh [BUILD_DIR] [INSTANCE_DIR] [NAME]
#
# Defaults: the 500-row test instances, NAME test500. Writes
# experiments/sc500/results/headroom/<NAME>_<rule>.csv and appends every
# finished run to data/logs/sc500_headroom.log. A run whose table row
# exists is skipped. The node counts are the result; the times are only
# comparable if nothing else ran meanwhile.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BUILD_DIR="${1:-$ROOT/cmake-build-release}"
INSTANCES="${2:-$ROOT/data/instances/sc500/test}"
NAME="${3:-test500}"
OUTPUT="$ROOT/experiments/sc500/results/headroom"
LOG="$ROOT/data/logs/sc500_headroom.log"
MODELS="$ROOT/experiments/sc500/models"
RULES=(relpscost mlp32 mlp32_v5 misfullstrong misfullstrong_nocutoff)

mkdir -p "$OUTPUT" "$(dirname "$LOG")"
mapfile -t instances < <(find "$INSTANCES" -maxdepth 1 -name '*.scp' | sort -V)
TOTAL=$((${#instances[@]} * ${#RULES[@]}))
trap 'rm -f -- "$OUTPUT/.run.csv"; rm -rf -- "$OUTPUT/.instance"' EXIT

for instance in "${instances[@]}"; do
    name="$(basename "$instance")"
    single="$OUTPUT/.instance"
    rm -rf -- "$single"
    mkdir -p "$single"
    ln -s "$instance" "$single/$name"

    for rule in "${RULES[@]}"; do
        table="$OUTPUT/${NAME}_${rule}.csv"

        if [[ -e "$table" ]] && grep -q "^$name," "$table"; then
            continue
        fi

        options=(--instances "$single" --problem setcover --seeds 0 --output "$OUTPUT/.run.csv")
        case "$rule" in
            mlp32*) options+=(--rules mislearned --model "$MODELS/$rule.model") ;;
            *) options+=(--rules "$rule") ;;
        esac

        rm -f -- "$OUTPUT/.run.csv"
        "$BUILD_DIR/mis-benchmark" "${options[@]}" >/dev/null

        [[ -e "$table" ]] || head -n 1 "$OUTPUT/.run.csv" >"$table"
        tail -n +2 "$OUTPUT/.run.csv" >>"$table"

        done_runs="$(cat "$OUTPUT/${NAME}"_*.csv | grep -vc '^instance,')"
        tail -n +2 "$OUTPUT/.run.csv" | awk -F, -v n="$done_runs" -v total="$TOTAL" \
            -v time="$(date +%H:%M:%S)" -v rule="$rule" \
            '{ print n, total, time, rule, $1, $7, $9, $11 }' >>"$LOG"
    done
done

echo "Headroom done: $OUTPUT"
