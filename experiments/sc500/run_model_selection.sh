#!/usr/bin/env bash
#
# Model selection on the set cover dataset, measured in SCIP on the
# validation instances (seeds 61..80, 3 SCIP seeds), never on the test set.
#
#   ablation   mlp32 on all 58 features against mlp32_graph on the 44
#              features of the graph (without the covering features),
#              with relpscost as the reference
#   curve SET  learning curve: the model of feature set SET (all or graph)
#              trained on the first 15 and 30 training instances (the
#              model on all 60 is the one of the ablation)
#   estimates  mlp32_v5, trained on the tables with the estimates of the
#              children (feature set version 5, sc500_v5), against mlp32
#              measured again in the same session
#
# Usage, from the repository root:
#   experiments/sc500/run_model_selection.sh ablation|curve SET|estimates [BUILD_DIR]
#
# Models go to experiments/sc500/models, result tables to
# experiments/sc500/results/valid_*.csv, and every finished run is
# appended to data/logs/sc500_selection.log (counter, time, stage, model,
# instance, seed, status, nodes, seconds). Tables that exist are not
# measured again. Do not run anything else meanwhile: the times are the
# result.
set -euo pipefail

STAGE="${1:-}"
SET="${2:-all}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BUILD_DIR="${3:-$ROOT/cmake-build-release}"
UV="${UV:-$HOME/.local/bin/uv}"

FEATURES="$ROOT/data/processed/features/sc500"
MODELS="$ROOT/experiments/sc500/models"
RESULTS="$ROOT/experiments/sc500/results"
VALID="$ROOT/data/instances/sc500/valid"
LOG="$ROOT/data/logs/sc500_selection.log"
COVERING="objective objective_relative objective_rank rows open_rows tight_rows open_row_free_min open_row_free_mean open_row_share_max open_row_share_mean open_row_fractional_mean down_deficit down_deficit_rank cost_per_open_row_rank"

mkdir -p "$MODELS" "$RESULTS" "$(dirname "$LOG")"

# Feature names of the graph alone, read from a table.
graph_features() {
    local table
    table="$(find "$FEATURES/train" -name '*.sb.features.csv' | head -n 1)"
    head -n 1 "$table" | tr ',' '\n' | sed -n '10,$p' | grep -vxF -f <(tr ' ' '\n' <<<"$COVERING")
}

# train NAME TRAIN_DIR SET [VALID_DIR]
train() {
    local name="$1" train_dir="$2" set="$3" valid_dir="${4:-$FEATURES/valid}" options=()

    if [[ -e "$MODELS/$name.model" ]]; then
        return 0
    fi

    if [[ "$set" == graph ]]; then
        mapfile -t names < <(graph_features)
        options=(--features "${names[@]}")
    fi

    "$UV" run --project "$ROOT" python "$ROOT/ml/train_branching_model.py" \
        --train "$train_dir" --valid "$valid_dir" \
        --hidden 32 32 --epochs 20 --seed 0 "${options[@]}" \
        --output "$MODELS/$name.model" >"$MODELS/$name.train.log" 2>&1
}

# Feature tables of the first COUNT training instances (seeds 1..COUNT).
subset() {
    local count="$1" directory="$ROOT/data/processed/features/sc500_n$1/train"

    mkdir -p "$directory"

    for seed in $(seq 1 "$count"); do
        local table="setcover_r500_c1000_d0.05_s$seed.sb.features.csv"
        ln -sf "$FEATURES/train/$table" "$directory/$table"
    done

    echo "$directory"
}

# measure LABEL TABLE RULES [MODEL]: benchmark on validation, logged.
measure() {
    local label="$1" table="$2" rules="$3" model="${4:-}" options=()

    if [[ -e "$table" ]]; then
        return 0
    fi

    [[ -n "$model" ]] && options=(--model "$model")

    "$BUILD_DIR/mis-benchmark" --instances "$VALID" --problem setcover \
        --rules "$rules" --seeds 0,1,2 --output "$table" "${options[@]}" |
        awk -v stage="$STAGE" -v label="$label" -v logfile="$LOG" \
            -v offset="$DONE" -v total="$TOTAL" '
        /^\[[0-9]+\/[0-9]+\]/ {
            split(substr($1, 2, length($1) - 2), r, "/")
            seed = $5; sub(/:$/, "", seed)
            status = $6; sub(/,$/, "", status)
            model = ($3 == "mislearned") ? label : $3
            printf "%d %d %s %s %s %s %s %s %s %s\n", offset + r[1], total, strftime("%H:%M:%S"), stage, model, $2, seed, status, $7, $9 >> logfile
            fflush(logfile)
        }'

    DONE=$((DONE + $(tail -n +2 "$table" | wc -l)))
}

DONE=0

case "$STAGE" in
    ablation)
        TOTAL=180
        train mlp32 "$FEATURES/train" all
        train mlp32_graph "$FEATURES/train" graph
        measure mlp32 "$RESULTS/valid_mlp32.csv" relpscost,mislearned "$MODELS/mlp32.model"
        measure mlp32_graph "$RESULTS/valid_mlp32_graph.csv" mislearned "$MODELS/mlp32_graph.model"
        ;;
    curve)
        TOTAL=120
        suffix=""
        [[ "$SET" == graph ]] && suffix="_graph"

        for count in 15 30; do
            name="mlp32${suffix}_n$count"
            train "$name" "$(subset "$count")" "$SET"
            measure "$name" "$RESULTS/valid_$name.csv" mislearned "$MODELS/$name.model"
        done
        ;;
    estimates)
        TOTAL=120
        v5="$ROOT/data/processed/features/sc500_v5"
        train mlp32_v5 "$v5/train" all "$v5/valid"
        measure mlp32_v5 "$RESULTS/valid_mlp32_v5.csv" mislearned "$MODELS/mlp32_v5.model"
        measure mlp32 "$RESULTS/valid_mlp32_again.csv" mislearned "$MODELS/mlp32.model"
        ;;
    *)
        sed -n '3,24p' "$0" | sed 's/^# \{0,1\}//' >&2
        exit 2
        ;;
esac
