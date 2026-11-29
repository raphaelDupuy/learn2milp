#!/usr/bin/env bash
#
# The covering features of set cover on the dominating set: the samples of
# dom_er150 (expert and dagger1) featurized again with the current feature
# set, whose covering features (version 4) and first-order estimates of the
# children (version 5) are computed on the closed neighbourhoods. Three
# models trained like mlp32_dagger1 (expert + on-policy samples):
#
#   mlp32_dagger1      44 features of the graph (trained before, 44-column tables)
#   mlp32_cov_dagger1  + the 14 covering features (58)
#   mlp32_v5_dagger1   + the 9 estimates of the children (67)
#
# measured in SCIP on the validation instances (seeds 61..80, SCIP seeds 0,
# 1, 2) with relpscost.
#
# Usage, from the repository root:
#   experiments/dom_er150/run_covering_features.sh [BUILD_DIR] [JOBS]
#
# Outputs: data/processed/features/dom_er150_v5{,_dagger1}/ (tables),
# experiments/dom_er150/models/, experiments/dom_er150/results/valid_*.csv,
# and every finished run in data/logs/dom_covering.log. Steps already done
# are skipped. Do not run anything else meanwhile: the times are the result.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BUILD_DIR="${1:-$ROOT/cmake-build-release}"
JOBS="${2:-6}"
UV="${UV:-$HOME/.local/bin/uv}"
FEATURES="$ROOT/data/processed/features"
RAW="$ROOT/data/raw/strong_branching"
MODELS="$ROOT/experiments/dom_er150/models"
RESULTS="$ROOT/experiments/dom_er150/results"
VALID="$ROOT/data/instances/dom_er150/valid"
LOG="$ROOT/data/logs/dom_covering.log"
TOTAL=240


mkdir -p "$RESULTS" "$(dirname "$LOG")"

# Tables of the current feature set, next to links to the same raw samples.
for set in dom_er150 dom_er150_dagger1; do
    [[ -e "$RAW/${set/dom_er150/dom_er150_v5}" ]] || ln -s "$set" "$RAW/${set/dom_er150/dom_er150_v5}"

    for split in train valid; do
        "$ROOT/scripts/featurize_strong_branching.sh" "$BUILD_DIR/mis-featurizer" \
            "$ROOT/data/instances/dom_er150/$split" "$RAW/$set/$split" \
            "$FEATURES/${set/dom_er150/dom_er150_v5}/$split" "$JOBS" | tail -n 1
    done
done

# train NAME [FEATURE NAMES...]
train() {
    local name="$1"
    shift

    if [[ -e "$MODELS/$name.model" ]]; then
        return 0
    fi

    local options=()
    [[ $# -gt 0 ]] && options=(--features "$@")

    "$UV" run --project "$ROOT" python "$ROOT/ml/train_branching_model.py" \
        --train "$FEATURES/dom_er150_v5/train" "$FEATURES/dom_er150_v5_dagger1/train" \
        --valid "$FEATURES/dom_er150_v5/valid" "$FEATURES/dom_er150_v5_dagger1/valid" \
        --hidden 32 32 --epochs 20 --seed 0 "${options[@]}" \
        --output "$MODELS/$name.model" >"$MODELS/$name.train.log" 2>&1
}

# Names of the 58 features: the graph and the covering features.
table="$(find "$FEATURES/dom_er150_v5/train" -name '*.sb.features.csv' | head -n 1)"
mapfile -t all < <(head -n 1 "$table" | tr ',' '\n' | sed -n '10,$p')
covering_set=("${all[@]:0:58}")

train mlp32_cov_dagger1 "${covering_set[@]}"
train mlp32_v5_dagger1

DONE=0

# measure LABEL TABLE RULES [MODEL]
measure() {
    local label="$1" table="$2" rules="$3" model="${4:-}" options=()

    if [[ -e "$table" ]]; then
        DONE=$((DONE + $(tail -n +2 "$table" | wc -l)))
        return 0
    fi

    [[ -n "$model" ]] && options=(--model "$model")

    "$BUILD_DIR/mis-benchmark" --instances "$VALID" --problem dominating \
        --rules "$rules" --seeds 0,1,2 --output "$table" "${options[@]}" |
        awk -v label="$label" -v logfile="$LOG" -v offset="$DONE" -v total="$TOTAL" '
        /^\[[0-9]+\/[0-9]+\]/ {
            split(substr($1, 2, length($1) - 2), r, "/")
            seed = $5; sub(/:$/, "", seed)
            status = $6; sub(/,$/, "", status)
            model = ($3 == "mislearned") ? label : $3
            printf "%d %d %s %s %s %s %s %s %s\n", offset + r[1], total, strftime("%H:%M:%S"), model, $2, seed, status, $7, $9 >> logfile
            fflush(logfile)
        }'

    DONE=$((DONE + $(tail -n +2 "$table" | wc -l)))
}

measure mlp32_dagger1 "$RESULTS/valid_mlp32_dagger1.csv" relpscost,mislearned "$MODELS/mlp32_dagger1.model"
measure mlp32_cov "$RESULTS/valid_mlp32_cov_dagger1.csv" mislearned "$MODELS/mlp32_cov_dagger1.model"
measure mlp32_v5 "$RESULTS/valid_mlp32_v5_dagger1.csv" mislearned "$MODELS/mlp32_v5_dagger1.model"

echo "Done: $RESULTS"
