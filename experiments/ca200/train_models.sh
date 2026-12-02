#!/usr/bin/env bash
#
# Trains the models of the combinatorial auction dataset on the training
# tables, early stopping on the validation tables:
#
#   mlp32        two hidden layers of 32 units, on every feature of the
#                tables (graph and packing features)
#   mlp32_graph  the same on the 44 features of the graph alone (the
#                conflict graph), without the packing features
#
# Usage, from the repository root:
#   experiments/ca200/train_models.sh
#
# Models go to experiments/ca200/models; a model that exists is not
# trained again.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
UV="${UV:-$HOME/.local/bin/uv}"
FEATURES="$ROOT/data/processed/features/ca200"
MODELS="$ROOT/experiments/ca200/models"
PACKING="profit profit_relative profit_rank packing_rows profit_per_row_rank saturated_rows row_slack_min row_share_min row_share_mean row_fractional_mean up_lost_profit up_net_loss down_refill_profit down_net_loss packing_estimated_score packing_estimated_score_rank lp_profit_share"

mkdir -p "$MODELS"

# Feature names of the graph alone, read from a table.
graph_features() {
    local table
    table="$(find "$FEATURES/train" -name '*.sb.features.csv' | head -n 1)"
    head -n 1 "$table" | tr ',' '\n' | sed -n '10,$p' | grep -vxF -f <(tr ' ' '\n' <<<"$PACKING")
}

# train NAME [FEATURE...]
train() {
    local name="$1"
    shift
    local options=()

    if [[ -e "$MODELS/$name.model" ]]; then
        return 0
    fi

    if [[ $# -gt 0 ]]; then
        options=(--features "$@")
    fi

    "$UV" run --project "$ROOT" python "$ROOT/ml/train_branching_model.py" \
        --train "$FEATURES/train" --valid "$FEATURES/valid" \
        --hidden 32 32 --epochs 20 --seed 0 "${options[@]}" \
        --output "$MODELS/$name.model" >"$MODELS/$name.train.log" 2>&1

    echo "Trained $name"
}

train mlp32
mapfile -t names < <(graph_features)
train mlp32_graph "${names[@]}"
