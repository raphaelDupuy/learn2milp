#!/usr/bin/env bash
#
# Time profile of the covering problems: SCIP's statistics of every run,
# for experiments/profile/time_breakdown.py. Three configurations on each
# set, SCIP seed 0: SCIP as shipped (default settings, relpscost), the
# study settings with relpscost, and the study settings with the learned
# rule.
#
#   dom_er150   dominating set, G(150, 0.067), test seeds 81..100
#   sc500       set cover 500 x 1,000, test seeds 81..100
#   sc1000      set cover 1,000 x 1,000 (transfer, seeds 1..20)
#
# Usage, from the repository root:
#   experiments/profile/run_covering_profile.sh [BUILD_DIR] [OUTPUT_DIR]
#
# Writes OUTPUT_DIR/stats/<set>__<config>/*.stats.json and
# OUTPUT_DIR/<set>__<config>.csv (default OUTPUT_DIR:
# experiments/profile/results/covering), and appends every finished run
# to data/logs/covering_profile.log, with the set and configuration. It
# resumes after an interruption: a run whose instance is in its table is
# skipped. Do not run anything else on the machine meanwhile: the times
# are the result.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BUILD_DIR="${1:-$ROOT/build}"
TOTAL=180
OUTPUT="${2:-$ROOT/experiments/profile/results/covering}"
LOG="$ROOT/data/logs/covering_profile.log"
BENCHMARK="$BUILD_DIR/mis-benchmark"

mkdir -p "$OUTPUT/stats" "$(dirname "$LOG")"

# set problem instance-directory model
SETS=(
    "dom_er150 dominating $ROOT/data/instances/dom_er150/test $ROOT/experiments/dom_er150/models/mlp32.model"
    "sc500 setcover $ROOT/data/instances/sc500/test $ROOT/experiments/sc500/models/mlp32.model"
    "sc1000 setcover $ROOT/data/instances/sc500/transfer1000 $ROOT/experiments/sc500/models/mlp32.model"
)

# config settings rule
CONFIGS=(
    "default default relpscost"
    "study_relpscost study relpscost"
    "study_learned study mislearned"
)

for entry in "${SETS[@]}"; do
    read -r set problem instances model <<<"$entry"

    # Configurations interleaved instance by instance, so that a drift of
    # the machine load affects them alike.
    for instance in $(find "$instances" -maxdepth 1 \( -name '*.mis' -o -name '*.scp' \) | sort); do
        name="$(basename "$instance")"
        single="$OUTPUT/.instance"
        rm -rf -- "$single"
        mkdir -p "$single"
        ln -s "$instance" "$single/$name"
        [[ -e "$instance.meta" ]] && ln -s "$instance.meta" "$single/$name.meta"

        for config_entry in "${CONFIGS[@]}"; do
            read -r config settings rule <<<"$config_entry"
            table="$OUTPUT/${set}__${config}.csv"
            stats="$OUTPUT/stats/${set}__${config}"
            mkdir -p "$stats"

            if [[ -e "$table" ]] && grep -q "^$name," "$table"; then
                continue
            fi

            # Statistics of a run interrupted before its table row.
            rm -f -- "$stats/${name%.*}__${rule}__s0.stats.json"

            run="$OUTPUT/.run.csv"
            rm -f -- "$run"
            options=(--instances "$single" --problem "$problem" --rules "$rule"
                     --settings "$settings" --seeds 0 --statistics-dir "$stats"
                     --output "$run")
            [[ "$rule" == mislearned ]] && options+=(--model "$model")

            "$BENCHMARK" "${options[@]}" >/dev/null

            if [[ ! -e "$table" ]]; then
                head -n 1 "$run" >"$table"
            fi
            tail -n +2 "$run" >>"$table"

            tail -n +2 "$run" | awk -F, -v set="$set" -v config="$config" \
                -v time="$(date +%H:%M:%S)" \
                -v total="$TOTAL" -v done="$(cat "$OUTPUT"/*.csv | grep -vc '^instance,')" \
                '{ print done, total, time, set, config, $1, $7, $9, $11 }' >>"$LOG"
        done
    done
done

rm -rf -- "$OUTPUT/.instance" "$OUTPUT/.run.csv"
echo "Profile done: $OUTPUT"
