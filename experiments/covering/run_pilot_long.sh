#!/usr/bin/env bash
#
# Set cover pilot with a longer time limit: the choices of full strong
# branching without side effects (vanillafullstrong_idempotent), from the
# optimum, on the 20 instances of 1,000 rows. With 900 s, about half of
# them reach the limit (about one node per second), and the margin of the
# pilot is only known on the easiest ones. relpscost runs again from the
# same optimum, so the table is complete on its own.
#
# Usage, from the repository root, after experiments/covering/run_pilot.sh
# (which writes the optimal solutions):
#   experiments/covering/run_pilot_long.sh
#
# Results in experiments/covering/results/pilot/setcover_long/, progress in
# data/logs/covering_pilot_long.log. Up to 10 hours with 4 jobs; Windows is
# kept awake meanwhile. Stop and resume as for run_pilot.sh. The node
# counts are the result, not the times.
set -euo pipefail

UV="${UV:-$HOME/.local/bin/uv}"
PILOT=(experiments/covering/pilot/covering_pilot.py)
INSTANCES=data/instances/covering/pilot
SOLUTIONS=experiments/covering/results/pilot/setcover/sol
OUTPUT=experiments/covering/results/pilot/setcover_long
LOG=data/logs/covering_pilot_long.log
TIME_LIMIT="${TIME_LIMIT:-7200}"
JOBS="${JOBS:-4}"

if [[ ! -d "$SOLUTIONS" ]]; then
    echo "No solutions in $SOLUTIONS: run experiments/covering/run_pilot.sh first." >&2
    exit 2
fi

# Keep Windows awake: a PowerShell process holds ES_CONTINUOUS |
# ES_SYSTEM_REQUIRED as long as the flag file exists (at most 20 hours).
mkdir -p "$OUTPUT"
flag="$OUTPUT/.awake"
touch "$flag"
trap 'rm -f -- "$flag"' EXIT

if command -v powershell.exe >/dev/null; then
    powershell.exe -NoProfile -Command "
        \$k = Add-Type -Name Power -Namespace Awake -PassThru -MemberDefinition '[DllImport(\"kernel32.dll\")] public static extern uint SetThreadExecutionState(uint flags);'
        \$k::SetThreadExecutionState([uint32]'0x80000001') | Out-Null
        \$end = (Get-Date).AddHours(20)
        while ((Test-Path -LiteralPath '$(wslpath -w "$flag")') -and ((Get-Date) -lt \$end)) { Start-Sleep -Seconds 30 }
    " </dev/null >/dev/null 2>&1 &
fi

"$UV" run --project ml python "${PILOT[@]}" run --instances "$INSTANCES" \
    --pattern 'setcover_r1000_c1000_d0.05_s*.scp' --output "$OUTPUT" \
    --time-limit "$TIME_LIMIT" --jobs "$JOBS" --progress-log "$LOG" \
    --rules default vanillafullstrong_idempotent --oracle "$SOLUTIONS"
"$UV" run --project ml python "${PILOT[@]}" summarize "$OUTPUT/results.csv"
