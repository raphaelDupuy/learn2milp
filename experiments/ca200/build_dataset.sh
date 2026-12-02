#!/usr/bin/env bash
#
# Combinatorial auctions with 200 items and 1,000 bids, from the generator
# of Gasse et al. (2019) (their "medium" size; their training size, 100
# items and 500 bids, is solved in a dozen nodes and leaves nothing to
# learn, see experiments/auction/run_pilot.sh).
#
#   train         seeds   1..60   strong branching samples collected
#   valid         seeds  61..80   strong branching samples collected
#   test          seeds  81..100  instances only (solver evaluation)
#   transfer300   seeds   1..20   300 items and 1,500 bids, instances only
#
# The expert makes about one node per second on this size: each
# collection stops after NODE_LIMIT nodes (default 300) or TIME_LIMIT
# seconds (default 1800).
#
# Usage, from the repository root:
#   experiments/ca200/build_dataset.sh [BUILD_DIR] [JOBS]
#
# Outputs (all ignored by git):
#   data/instances/ca200/{train,valid,test,transfer300}/  instances
#   data/raw/strong_branching/ca200/{train,valid}/        samples
#   data/processed/features/ca200/{train,valid}/          training tables
#
# Generation, collection and feature computation resume where they
# stopped.
set -euo pipefail

BUILD_DIR="${1:-build}"
JOBS="${2:-4}"
NODE_LIMIT="${NODE_LIMIT:-300}"
TIME_LIMIT="${TIME_LIMIT:-1800}"

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
INSTANCES="$ROOT/data/instances/ca200"
SAMPLES="$ROOT/data/raw/strong_branching/ca200"
FEATURES="$ROOT/data/processed/features/ca200"
UV="${UV:-$HOME/.local/bin/uv}"

generate() {
    local split="$1" items="$2" bids="$3" seeds="$4"

    "$UV" run --project "$ROOT" python \
        "$ROOT/experiments/covering/pilot/covering_pilot.py" generate-cauctions \
        --items "$items" --bids "$bids" --seeds "$seeds" \
        --output "$INSTANCES/$split" >/dev/null

    echo "Instances: $split"
}

generate train 200 1000 1-60
generate valid 200 1000 61-80
generate test 200 1000 81-100
generate transfer300 300 1500 1-20

for split in train valid; do
    PROBLEM=cauctions NODE_LIMIT="$NODE_LIMIT" \
        "$ROOT/scripts/collect_strong_branching.sh" \
        "$BUILD_DIR/mis-collector" \
        "$INSTANCES/$split" \
        "$SAMPLES/$split" \
        "$JOBS" \
        "$TIME_LIMIT"
done

for split in train valid; do
    "$ROOT/scripts/featurize_strong_branching.sh" \
        "$BUILD_DIR/mis-featurizer" \
        "$INSTANCES/$split" \
        "$SAMPLES/$split" \
        "$FEATURES/$split" \
        "$JOBS"
done
