#!/usr/bin/env bash
#
# Set cover with 500 rows and 1,000 columns, density 0.05, costs 1 to 100:
# the generator and the training size of Gasse et al. (2019).
#
#   train        seeds   1..60   strong branching samples collected
#   valid        seeds  61..80   strong branching samples collected
#   test         seeds  81..100  instances only (solver evaluation)
#   transfer1000 seeds   1..20   1,000 rows, instances only (the instances
#                                of the covering pilot)
#
# The trees are very uneven on this size (from a few nodes to more than
# 10,000 with relpscost), and the expert makes about one node per second:
# each collection stops after NODE_LIMIT nodes (default 300) or TIME_LIMIT
# seconds (default 1800).
#
# Usage, from the repository root:
#   experiments/sc500/build_dataset.sh [BUILD_DIR] [JOBS]
#
# Outputs (all ignored by git):
#   data/instances/sc500/{train,valid,test,transfer1000}/  instances
#   data/raw/strong_branching/sc500/{train,valid}/          samples
#   data/processed/features/sc500/{train,valid}/            training tables
#
# Generation, collection and feature computation resume where they
# stopped.
set -euo pipefail

BUILD_DIR="${1:-build}"
JOBS="${2:-4}"
NODE_LIMIT="${NODE_LIMIT:-300}"
TIME_LIMIT="${TIME_LIMIT:-1800}"

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
INSTANCES="$ROOT/data/instances/sc500"
SAMPLES="$ROOT/data/raw/strong_branching/sc500"
FEATURES="$ROOT/data/processed/features/sc500"
UV="${UV:-$HOME/.local/bin/uv}"

generate() {
    local split="$1" rows="$2" seeds="$3"

    "$UV" run --project "$ROOT" python \
        "$ROOT/experiments/covering/pilot/covering_pilot.py" generate-setcover \
        --rows "$rows" --cols 1000 --density 0.05 --seeds "$seeds" \
        --output "$INSTANCES/$split" >/dev/null

    echo "Instances: $split"
}

generate train 500 1-60
generate valid 500 61-80
generate test 500 81-100
generate transfer1000 1000 1-20

for split in train valid; do
    PROBLEM=setcover NODE_LIMIT="$NODE_LIMIT" \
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
