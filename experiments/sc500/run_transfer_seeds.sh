#!/usr/bin/env bash
#
# More 1,000-row transfer measurements of the two set cover models, mlp32
# (58 features) and mlp32_v5 (67 features), to check the gain of mlp32_v5
# on larger trees measured on 20 instances with one SCIP seed:
#
#   transfer1000       seeds 1..20, SCIP seeds 1 and 2 (seed 0 is in session3)
#   transfer1000_more  seeds 21..50, SCIP seeds 0, 1 and 2
#
# The two models are interleaved on every (instance, SCIP seed) in one
# session. Windows is kept awake while the script runs; a run during which
# the wall clock moved more than the uptime (the PC was suspended, and SCIP
# counts the time asleep) goes to <table>.suspended and is not kept.
#
# Usage, from the repository root:
#   experiments/sc500/run_transfer_seeds.sh [BUILD_DIR]
#
# Writes experiments/sc500/results/transfer1000_<model>_session4.csv and
# appends every finished run to data/logs/sc500_transfer_seeds.log. A run
# whose table row exists is skipped.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BUILD_DIR="${1:-$ROOT/cmake-build-release}"
RESULTS="$ROOT/experiments/sc500/results"
INSTANCES="$ROOT/data/instances/sc500"
LOG="$ROOT/data/logs/sc500_transfer_seeds.log"
TOTAL=260

mkdir -p "$(dirname "$LOG")"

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

# runs SET SEEDS
runs() {
    local set="$1" seeds="$2"

    for instance in $(find "$INSTANCES/$set" -name '*.scp' | sort -V); do
        name="$(basename "$instance")"
        single="$RESULTS/.instance"
        rm -rf -- "$single"
        mkdir -p "$single"
        ln -s "$instance" "$single/$name"

        for seed in $seeds; do
            for model in mlp32 mlp32_v5; do
                table="$RESULTS/transfer1000_${model}_session4.csv"

                if [[ -e "$table" ]] && grep -q "^$name,[^,]*,[^,]*,[^,]*,[^,]*,$seed," "$table"; then
                    continue
                fi

                rm -f -- "$RESULTS/.run.csv"
                wall_start="$(date +%s.%N)"
                up_start="$(cut -d' ' -f1 /proc/uptime)"
                "$BUILD_DIR/mis-benchmark" --instances "$single" --problem setcover \
                    --rules mislearned --model "$ROOT/experiments/sc500/models/$model.model" \
                    --seeds "$seed" --output "$RESULTS/.run.csv" >/dev/null
                drift="$(awk -v w0="$wall_start" -v w1="$(date +%s.%N)" -v u0="$up_start" \
                    -v u1="$(cut -d' ' -f1 /proc/uptime)" 'BEGIN { print (w1 - w0) - (u1 - u0) }')"

                target="$table"
                status_note=""
                if awk -v d="$drift" 'BEGIN { exit !(d > 5) }'; then
                    target="$table.suspended"
                    status_note="SUSPENDED"
                fi

                [[ -e "$target" ]] || head -n 1 "$RESULTS/.run.csv" >"$target"
                tail -n +2 "$RESULTS/.run.csv" >>"$target"

                done_runs="$(cat "$RESULTS"/transfer1000_*_session4.csv | grep -vc '^instance,')"
                tail -n +2 "$RESULTS/.run.csv" | awk -F, -v n="$done_runs" -v total="$TOTAL" \
                    -v time="$(date +%H:%M:%S)" -v model="$model" -v note="$status_note" \
                    '{ print n, total, time, model, $1, $6, (note != "" ? note : $7), $9, $11 }' >>"$LOG"
            done
        done
    done
}

runs transfer1000 "1 2"
runs transfer1000_more "0 1 2"

echo "Transfer seeds done"
