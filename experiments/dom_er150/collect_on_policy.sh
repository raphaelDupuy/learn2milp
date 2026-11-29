#!/usr/bin/env bash
#
# On-policy samples for the dom_er150 dataset: the training and validation
# instances are solved again as dominating set problems, the search
# following a trained model while full strong branching still labels
# every visited node.
#
# Usage, from the repository root:
#   experiments/dom_er150/collect_on_policy.sh MODEL NAME [BUILD_DIR] [JOBS]
#
#   MODEL  model file driving the search, e.g.
#          experiments/dom_er150/models/mlp32.model
#   NAME   name of the new sample set, e.g. dagger1
#
# Outputs (ignored by git):
#   data/raw/strong_branching/dom_er150_NAME/{train,valid}/   samples
#   data/processed/features/dom_er150_NAME/{train,valid}/     training tables
#
# Collection and feature computation resume where they stopped. A model
# is then trained on the expert's samples and the new ones together, as
# described in scripts/collect_on_policy.sh.
set -euo pipefail

if [[ $# -lt 2 || $# -gt 4 ]]; then
    sed -n '3,21p' "$0" | sed 's/^# \{0,1\}//' >&2
    exit 2
fi

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"

PROBLEM=dominating exec "$ROOT/scripts/collect_on_policy.sh" dom_er150 "$@"
