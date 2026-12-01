#!/usr/bin/env bash
#
# Combinatorial auction pilot, as the covering pilot: is there a margin for
# imitating full strong branching, and does it survive when the optimum is
# given first? The generator of Gasse et al. (2019), 20 instances of 100
# items x 500 bids (their training size) and of 200 x 1,000 (their medium
# transfer size). For each size:
#   1. relpscost, writing the best solution (the oracle of step 3);
#   2. full strong branching and vanillafullstrong;
#   3. the three rules again, from the solution of step 1.
#
# Usage, from the repository root:
#   experiments/auction/run_pilot.sh
#
# Stop and resume as for experiments/covering/run_pilot.sh. The solves run
# JOBS at a time: the node counts are the result, not the times.
set -euo pipefail

UV="${UV:-$HOME/.local/bin/uv}"
PILOT=(experiments/covering/pilot/covering_pilot.py)
INSTANCES=data/instances/auction/pilot
RESULTS=experiments/auction/results/pilot
TIME_LIMIT="${TIME_LIMIT:-900}"
JOBS="${JOBS:-4}"
LOG=data/logs/auction_pilot.log

pilot() { "$UV" run --project ml python "${PILOT[@]}" "$@"; }

pilot generate-cauctions --items 100 --bids 500 --seeds 1-20 --output "$INSTANCES" >/dev/null
pilot generate-cauctions --items 200 --bids 1000 --seeds 1-20 --output "$INSTANCES" >/dev/null

for size in i100_b500 i200_b1000; do
    out="$RESULTS/$size"
    common=(--instances "$INSTANCES" --pattern "cauctions_${size}_s*.cauc" --output "$out"
            --time-limit "$TIME_LIMIT" --jobs "$JOBS" --progress-log "$LOG")
    pilot run "${common[@]}" --rules default --write-solutions "$out/sol"
    pilot run "${common[@]}" --rules fullstrong vanillafullstrong
    pilot run "${common[@]}" --rules default fullstrong vanillafullstrong --oracle "$out/sol"
done

for size in i100_b500 i200_b1000; do
    pilot summarize "$RESULTS/$size/results.csv"
done
