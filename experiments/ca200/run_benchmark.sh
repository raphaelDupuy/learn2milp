#!/usr/bin/env bash
#
# Measures branching rules on a set of combinatorial auction instances,
# one run at a time, the configurations interleaved on every instance and
# SCIP seed. A configuration is relpscost, pscost or a model of
# experiments/ca200/models (run with the rule mislearned); MODEL_D<k> runs
# the model with relpscost at the nodes of depth below k (--fallback-depth).
#
# Windows is kept awake while the script runs; a run during which the
# wall clock moved more than the uptime (the PC was suspended, and SCIP
# counts the time asleep) goes to <table>.suspended and is not kept.
#
# Usage, from the repository root:
#   experiments/ca200/run_benchmark.sh SET "SEEDS" CONFIG...
#
#   SET     a directory of data/instances/ca200 (valid, test, transfer300)
#   SEEDS   SCIP seeds, for instance "0 1 2"
#
# Writes <SET>_<CONFIG>.csv in experiments/ca200/results (or RESULTS_DIR)
# and appends every finished run to data/logs/ca200_benchmark.log (counter,
# time, config, instance, seed, status, nodes, seconds). A run whose table
# row exists is skipped. Do not run anything else meanwhile: the times are
# the result.
set -euo pipefail

if [[ $# -lt 3 ]]; then
    sed -n '3,23p' "$0" | sed 's/^# \{0,1\}//' >&2
    exit 2
fi

SET="$1"
SEEDS="$2"
shift 2
CONFIGS=("$@")

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT/cmake-build-release}"
INSTANCES="$ROOT/data/instances/ca200/$SET"
MODELS="$ROOT/experiments/ca200/models"
RESULTS="${RESULTS_DIR:-$ROOT/experiments/ca200/results}"
LOG="$ROOT/data/logs/ca200_benchmark.log"

mkdir -p "$RESULTS" "$(dirname "$LOG")"
mapfile -t instances < <(find "$INSTANCES" -maxdepth 1 -name '*.cauc' | sort -V)
read -r -a seeds <<<"$SEEDS"
TOTAL=$((${#instances[@]} * ${#seeds[@]} * ${#CONFIGS[@]}))

for config in "${CONFIGS[@]}"; do
    model="${config%_D[0-9]*}"
    if [[ "$config" != relpscost && "$config" != pscost && ! -e "$MODELS/$model.model" ]]; then
        echo "No model $MODELS/$model.model" >&2
        exit 2
    fi
done

# Keep Windows awake: a PowerShell process holds ES_CONTINUOUS |
# ES_SYSTEM_REQUIRED as long as the flag file exists (at most 20 hours).
flag="$RESULTS/.awake"
touch "$flag"
trap 'rm -f -- "$flag" "$RESULTS/.run.csv"; rm -rf -- "$RESULTS/.instance"' EXIT

if command -v powershell.exe >/dev/null; then
    powershell.exe -NoProfile -Command "
        \$k = Add-Type -Name Power -Namespace Awake -PassThru -MemberDefinition '[DllImport(\"kernel32.dll\")] public static extern uint SetThreadExecutionState(uint flags);'
        \$k::SetThreadExecutionState([uint32]'0x80000001') | Out-Null
        \$end = (Get-Date).AddHours(20)
        while ((Test-Path -LiteralPath '$(wslpath -w "$flag")') -and ((Get-Date) -lt \$end)) { Start-Sleep -Seconds 30 }
    " </dev/null >/dev/null 2>&1 &
fi

count=0

for instance in "${instances[@]}"; do
    name="$(basename "$instance")"
    single="$RESULTS/.instance"
    rm -rf -- "$single"
    mkdir -p "$single"
    ln -s "$instance" "$single/$name"

    for seed in "${seeds[@]}"; do
        for config in "${CONFIGS[@]}"; do
            count=$((count + 1))
            table="$RESULTS/${SET}_${config}.csv"

            if [[ -e "$table" ]] && grep -q "^$name,[^,]*,[^,]*,[^,]*,[^,]*,$seed," "$table"; then
                continue
            fi

            options=(--instances "$single" --problem cauctions --seeds "$seed" --output "$RESULTS/.run.csv")
            case "$config" in
                relpscost | pscost) options+=(--rules "$config") ;;
                *_D[0-9]*) options+=(--rules mislearned --model "$MODELS/${config%_D[0-9]*}.model"
                                     --fallback-depth "${config##*_D}") ;;
                *) options+=(--rules mislearned --model "$MODELS/$config.model") ;;
            esac

            rm -f -- "$RESULTS/.run.csv"
            wall_start="$(date +%s.%N)"
            up_start="$(cut -d' ' -f1 /proc/uptime)"
            "$BUILD_DIR/mis-benchmark" "${options[@]}" >/dev/null
            drift="$(awk -v w0="$wall_start" -v w1="$(date +%s.%N)" -v u0="$up_start" \
                -v u1="$(cut -d' ' -f1 /proc/uptime)" 'BEGIN { print (w1 - w0) - (u1 - u0) }')"

            target="$table"
            note=""
            if awk -v d="$drift" 'BEGIN { exit !(d > 5) }'; then
                target="$table.suspended"
                note="SUSPENDED"
            fi

            [[ -e "$target" ]] || head -n 1 "$RESULTS/.run.csv" >"$target"
            tail -n +2 "$RESULTS/.run.csv" >>"$target"

            tail -n +2 "$RESULTS/.run.csv" | awk -F, -v n="$count" -v total="$TOTAL" \
                -v time="$(date +%H:%M:%S)" -v config="$config" -v note="$note" \
                '{ print n, total, time, config, $1, $6, (note != "" ? note : $7), $9, $11 }' >>"$LOG"
        done
    done
done

echo "Benchmark done: $SET"
