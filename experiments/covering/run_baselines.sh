#!/usr/bin/env bash
#
# The two checks of "Two more baselines" (MIS) on the covering problems:
# is the learned rule better than pscost, the cheapest informed rule that
# never runs strong branching, and does it keep its lead over relpscost
# with SCIP's default settings, which separate cuts at the nodes? Five
# configurations, interleaved on each instance, SCIP seed 0:
#
#   study_relpscost    study settings, relpscost
#   study_pscost       study settings, pscost
#   study_learned      study settings, learned rule
#   default_relpscost  SCIP as shipped
#   default_learned    SCIP's default settings, learned rule
#
# on three sets, with the model reported for each:
#
#   dom_er150   dominating set, G(150, 0.067), test seeds 81..100, mlp32
#   sc500       set cover 500 x 1,000, test seeds 81..100, mlp32_v5
#   sc1000      set cover 1,000 x 1,000 (transfer, seeds 1..20), mlp32_v5
#
# Windows is kept awake while the script runs; a run during which the wall
# clock moved more than the uptime (the PC was suspended, and SCIP counts
# the time asleep) goes to <table>.suspended and is not kept.
#
# Usage, from the repository root:
#   experiments/covering/run_baselines.sh [BUILD_DIR]
#
# Writes experiments/covering/results/baselines/<set>__<config>.csv and
# SCIP's statistics of every run in stats/<set>__<config>/ (OUTPUT
# overrides the directory), and appends every finished run to
# data/logs/covering_baselines.log (LOG overrides it). A run whose instance
# is in its table is skipped, so the script resumes where it stopped. Do
# not run anything else meanwhile: the times are the result.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BUILD_DIR="${1:-$ROOT/cmake-build-release}"
OUTPUT="${OUTPUT:-$ROOT/experiments/covering/results/baselines}"
LOG="${LOG:-$ROOT/data/logs/covering_baselines.log}"
LIMIT="${LIMIT:-0}"   # instances per set, 0 for all (for a quick check)

# set problem instance-directory model
SETS=(
    "dom_er150 dominating $ROOT/data/instances/dom_er150/test $ROOT/experiments/dom_er150/models/mlp32.model"
    "sc500 setcover $ROOT/data/instances/sc500/test $ROOT/experiments/sc500/models/mlp32_v5.model"
    "sc1000 setcover $ROOT/data/instances/sc500/transfer1000 $ROOT/experiments/sc500/models/mlp32_v5.model"
)

# config settings rule
CONFIGS=(
    "study_relpscost study relpscost"
    "study_pscost study pscost"
    "study_learned study mislearned"
    "default_relpscost default relpscost"
    "default_learned default mislearned"
)

list_instances() {
    local all
    all="$(find "$1" -maxdepth 1 \( -name '*.mis' -o -name '*.scp' \) | sort -V)"
    if [[ "$LIMIT" -gt 0 ]]; then head -n "$LIMIT" <<<"$all"; else echo "$all"; fi
}

TOTAL=0
for entry in "${SETS[@]}"; do
    read -r _ _ instances _ <<<"$entry"
    TOTAL=$((TOTAL + $(list_instances "$instances" | wc -l) * ${#CONFIGS[@]}))
done

mkdir -p "$OUTPUT/stats" "$(dirname "$LOG")"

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

for entry in "${SETS[@]}"; do
    read -r set problem instances model <<<"$entry"

    for instance in $(list_instances "$instances"); do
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

            rm -f -- "$stats/${name%.*}__${rule}__s0.stats.json" "$OUTPUT/.run.csv"
            options=(--instances "$single" --problem "$problem" --rules "$rule"
                     --settings "$settings" --seeds 0 --statistics-dir "$stats"
                     --output "$OUTPUT/.run.csv")
            [[ "$rule" == mislearned ]] && options+=(--model "$model")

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
                -v time="$(date +%H:%M:%S)" -v set="$set" -v config="$config" -v note="$note" \
                '{ print n, total, time, set, config, $1, (note != "" ? note : $7), $9, $11 }' >>"$LOG"
        done
    done
done

echo "Baselines done: $OUTPUT"
