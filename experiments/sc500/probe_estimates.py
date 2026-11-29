"""How well single features predict full strong branching on set cover.

For the usable validation samples (the expert's choice is meaningful and
every candidate was evaluated), reads the feature tables and the raw
candidate tables, and reports:

- per feature, the decision of a rule that branches on the candidate with
  the largest (or smallest) value: share of the nodes where it is the
  expert's candidate, and score ratio (strong branching score of the
  chosen candidate over the best score of the node);
- the mean per-node Spearman correlation between the first-order
  estimates of the children and what strong branching measured.

    ~/.local/bin/uv run python experiments/sc500/probe_estimates.py \\
        data/processed/features/sc500_v5/valid data/raw/strong_branching/sc500/valid
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RULES = [
    ("estimated_score", "max"), ("estimated_score_rank", "max"),
    ("down_net_change", "max"), ("up_net_change", "max"),
    ("down_replacement_cost", "max"), ("up_freed_cost", "max"),
    ("pseudocost_score", "max"), ("fractionality", "max"),
    ("down_deficit", "max"), ("cost_per_open_row_rank", "min"),
    ("lp_cost_share", "max"), ("open_rows", "max"),
]

CORRELATIONS = [
    ("down_net_change", "down_gain"), ("down_replacement_cost", "down_gain"),
    ("up_net_change", "up_gain"), ("estimated_score", "score"),
    ("pseudocost_score", "score"),
]


def load(features_dir, raw_dir):
    frames = []
    for table in sorted(Path(features_dir).glob("*.sb.features.csv")):
        name = table.name[: -len(".sb.features.csv")]
        f = pd.read_csv(table)
        raw = pd.read_csv(Path(raw_dir) / f"{name}.sb.candidates.csv",
                          usecols=["sample_index", "candidate_position", "down_gain", "up_gain",
                                   "down_gain_valid", "up_gain_valid"])
        f = f.merge(raw, on=["sample_index", "candidate_position"])
        f["node"] = name + ":" + f["sample_index"].astype(str)
        frames.append(f)
    data = pd.concat(frames, ignore_index=True)
    usable = data.groupby("node").filter(
        lambda g: g["node_cutoff"].iloc[0] == 0 and g["expert_selection_valid"].iloc[0] == 1
        and g["evaluated"].all())
    return usable


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("features")
    parser.add_argument("raw")
    args = parser.parse_args()

    data = load(args.features, args.raw)
    nodes = data.groupby("node")
    print(f"{nodes.ngroups} usable nodes, {len(data)} candidates\n")

    print(f"{'rule':28} {'expert':>7} {'score ratio':>12}")
    for feature, sense in RULES:
        if feature not in data:
            continue
        index = nodes[feature].idxmax() if sense == "max" else nodes[feature].idxmin()
        chosen = data.loc[index]
        best = nodes["score"].max().loc[chosen["node"]].to_numpy()
        ratio = np.where(best > 0, chosen["score"].to_numpy() / np.where(best > 0, best, 1), 1.0)
        print(f"{feature + ' (' + sense + ')':28} {chosen['expert_selected'].mean():7.3f} {ratio.mean():12.3f}")

    print(f"\n{'estimate':24} {'measured':10} {'Spearman':>9}")
    for feature, target in CORRELATIONS:
        values = []
        for _, g in nodes:
            if len(g) < 3:
                continue
            valid = g if target == "score" else g[g[target + "_valid"] == 1]
            if len(valid) < 3 or valid[feature].nunique() < 2 or valid[target].nunique() < 2:
                continue
            values.append(valid[feature].rank().corr(valid[target].rank()))
        print(f"{feature:24} {target:10} {np.nanmean(values):9.3f}")


if __name__ == "__main__":
    main()
