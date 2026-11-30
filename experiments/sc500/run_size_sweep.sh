#!/usr/bin/env bash
#
# Time and nodes of the set cover rules as a function of the number of rows:
# 1,000 columns, density 0.05, 400 to 1,000 rows by steps of 100, 30
# instances per size (generation seeds 101..130, outside the training,
# validation and test seeds), SCIP seed 0, study settings. Three rules:
# relpscost, mlp32 and mlp32_v5, trained at 500 rows.
#
# The runs are interleaved: for each generation seed, every size, and for
# each instance the three rules in a row. A run stopped early thus leaves
# every size with the same instances. Windows is kept awake while the
# script runs; a run during which the wall clock moved more than the uptime
# (the PC was suspended, and SCIP counts the time asleep) goes to
# <table>.suspended and is not kept.
#
# Usage, from the repository root (instances first, once):
#   for r in 400 500 600 700 800 900 1000; do
#       ~/.local/bin/uv run python experiments/covering/pilot/covering_pilot.py \
#           generate-setcover --rows $r --cols 1000 --density 0.05 --seeds 101-130 \
#           --output data/instances/sc_sizes/r$r
#   done
#   experiments/sc500/run_size_sweep.sh [BUILD_DIR]
#
# Writes experiments/sc500/results/sizes/<rule>.csv (OUTPUT overrides the
# directory) and appends every finished run to data/logs/sc500_sizes.log
# (LOG overrides it). A run whose table row exists is skipped, so the script
# resumes where it stopped. Do not run anything else meanwhile: the times
# are the result. Plot: experiments/sc500/size_curve.py.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BUILD_DIR="${1:-$ROOT/cmake-build-release}"
INSTANCES="$ROOT/data/instances/sc_sizes"
OUTPUT="${OUTPUT:-$ROOT/experiments/sc500/results/sizes}"
LOG="${LOG:-$ROOT/data/logs/sc500_sizes.log}"
MODELS="$ROOT/experiments/sc500/models"
SIZES="${SIZES:-400 500 600 700 800 900 1000}"
SEEDS="${SEEDS:-$(seq 101 130)}"
RULES=(relpscost mlp32 mlp32_v5)
TOTAL=$(($(wc -w <<<"$SIZES") * $(wc -w <<<"$SEEDS") * ${#RULES[@]}))

mkdir -p "$OUTPUT" "$(dirname "$LOG")"

# Keep Windows awake: a PowerShell process holds ES_CONTINUOUS |
# ES_SYSTEM_REQUIRED as long as the flag file exists (at most 20 hours).
flag="$OUTPUT/.awake"
touch "$flag"
trap 'rm -f -- "$flag" "$OUTPUT/.run.csv"; rm -rf -- "$OUTPUT/.instance"' EXIT

if command -v powershell.exe >/dev/null; then
    powershell.exe -NoProfile -Command "
        \$k = Add-Type -Name Power -Namespace Awake -PassThru -MemberDefinition '[DllImport(\"kernel32.dll\")] public static extern uint SetThreadExecutionState(uint flags);'
        \$k::SetThreadExecutionState([uint32]'0x80000001') | Out-Null
        \$end = (Get-Date).AddHours(20)
        while ((Test-Path -LiteralPath '$(wslpath -w "$flag")') -and ((Get-Date) -lt \$end)) { Start-Sleep -Seconds 30 }
    " </dev/null >/dev/null 2>&1 &
fi

for seed in $SEEDS; do
    for rows in $SIZES; do
        name="setcover_r${rows}_c1000_d0.05_s${seed}.scp"
        instance="$INSTANCES/r$rows/$name"
        [[ -e "$instance" ]] || { echo "Missing instance: $instance" >&2; exit 1; }

        single="$OUTPUT/.instance"
        rm -rf -- "$single"
        mkdir -p "$single"
        ln -s "$instance" "$single/$name"

        for rule in "${RULES[@]}"; do
            table="$OUTPUT/$rule.csv"

            if [[ -e "$table" ]] && grep -q "^$name," "$table"; then
                continue
            fi

            options=(--instances "$single" --problem setcover --seeds 0 --output "$OUTPUT/.run.csv")
            if [[ "$rule" == relpscost ]]; then
                options+=(--rules relpscost)
            else
                options+=(--rules mislearned --model "$MODELS/$rule.model")
            fi

            rm -f -- "$OUTPUT/.run.csv"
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

            [[ -e "$target" ]] || head -n 1 "$OUTPUT/.run.csv" >"$target"
            tail -n +2 "$OUTPUT/.run.csv" >>"$target"

            done_runs="$(cat "$OUTPUT"/*.csv | grep -vc '^instance,')"
            tail -n +2 "$OUTPUT/.run.csv" | awk -F, -v n="$done_runs" -v total="$TOTAL" \
                -v time="$(date +%H:%M:%S)" -v rule="$rule" -v rows="$rows" -v note="$note" \
                '{ print n, total, time, rule, rows, $1, (note != "" ? note : $7), $9, $11 }' >>"$LOG"
        done
    done
done

echo "Size sweep done: $OUTPUT"
