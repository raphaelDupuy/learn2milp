"""Offline probe, on maximum independent set, of what helped on set cover.

The MIS features already hold first-order estimates of the two children:
up_mass_change (LP value lost when x is set to 1 and its neighbours to 0)
and down_room (room left for the neighbours to grow when x is set to 0).
This probe adds what set cover had on top of them, computed in Python:

  est_down       x - down_room: LP value lost at first order when x is 0
  est_up         up_mass_change
  est_score      max(est_down, e) * max(est_up, e), e = 1e-6, in the form
                 of the strong branching score
  est_score_rank share of the candidates of the node with a smaller est_score
  dominated      1 if a free neighbour u has a closed neighbourhood, among
                 the free vertices, contained in that of the candidate (u
                 can replace it in any independent set)

and reports, on the usable validation samples, the decisions of rules that
follow one feature, the per-node Spearman correlation of the estimates with
the strong branching gains, and the validation metrics of the perceptron
trained with and without these features (two training seeds each).

    ~/.local/bin/uv run python experiments/er125_p01/probe_estimates.py \\
        --train data/processed/features/er125_p01/train \\
        --valid data/processed/features/er125_p01/valid --instances data/instances
"""
import argparse
import dataclasses
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ml"))

from branching_data import (  # noqa: E402
    FREE_LP_ZERO, FRACTIONAL, BranchingDataset, load_feature_tables, raw_samples_directory,
)
from train_branching_model import decision_metrics, predict, train  # noqa: E402

NAMES = ["est_down", "est_up", "est_score", "est_score_rank", "dominated"]
EPSILON = 1e-6


def estimates(dataset: BranchingDataset) -> np.ndarray:
    """One row of the new features per candidate."""
    assert dataset.states is not None and dataset.state_offsets is not None
    assert dataset.instance_edges is not None
    column = {name: dataset.feature_names.index(name) for name in ["lp_value", "down_room", "up_mass_change"]}
    out = np.zeros((dataset.number_of_candidates, len(NAMES)), np.float32)
    # Closed neighbourhoods of each instance, as a boolean matrix; the number
    # of vertices is the length of the state vector of its samples.
    adjacency: list[np.ndarray | None] = []

    for index, edges in enumerate(dataset.instance_edges):
        samples = np.flatnonzero(dataset.instance == index)

        if len(samples) == 0:
            adjacency.append(None)
            continue

        n = int(dataset.state_offsets[samples[0] + 1] - dataset.state_offsets[samples[0]])
        a = np.eye(n, dtype=bool)
        a[edges[:, 0], edges[:, 1]] = True
        a[edges[:, 1], edges[:, 0]] = True
        adjacency.append(a)

    for sample in range(dataset.number_of_samples):
        rows = slice(int(dataset.offsets[sample]), int(dataset.offsets[sample + 1]))
        f = dataset.features[rows]
        x = f[:, column["lp_value"]]
        down = x - f[:, column["down_room"]]
        up = f[:, column["up_mass_change"]]
        score = np.maximum(down, EPSILON) * np.maximum(up, EPSILON)
        rank = (score[None, :] < score[:, None]).sum(1) / len(score)

        states = dataset.states[dataset.state_offsets[sample] : dataset.state_offsets[sample + 1]]
        free = (states >= FREE_LP_ZERO) & (states <= FRACTIONAL)
        closed = adjacency[int(dataset.instance[sample])] & free[None, :]
        # outside[u, v] = number of free vertices in N[u] but not in N[v].
        outside = closed.astype(np.float32) @ (~closed).T.astype(np.float32)
        candidates = dataset.vertices[rows]
        replace = closed[:, candidates] & free[:, None] & (outside[:, candidates] == 0)
        replace[candidates, np.arange(len(candidates))] = False

        out[rows, 0] = down
        out[rows, 1] = up
        out[rows, 2] = score
        out[rows, 3] = rank
        out[rows, 4] = replace.any(0)

    return out


def with_estimates(dataset: BranchingDataset) -> BranchingDataset:
    return dataclasses.replace(
        dataset,
        features=np.concatenate([dataset.features, estimates(dataset)], axis=1),
        feature_names=dataset.feature_names + NAMES,
    )


def single_feature_rules(dataset: BranchingDataset) -> None:
    """Decisions of rules that branch on the largest value of one feature,
    and per-node Spearman correlations with the strong branching gains."""
    frames = []

    for index, name in enumerate(dataset.instance_names):
        samples = np.flatnonzero(dataset.instance == index)

        if len(samples) == 0:
            continue

        directory = raw_samples_directory(dataset.source_directories[int(dataset.source[samples[0]])])
        raw = pd.read_csv(directory / f"{name}.sb.candidates.csv",
                          usecols=["sample_index", "vertex_id", "down_gain", "up_gain",
                                   "down_gain_valid", "up_gain_valid"])
        for sample in samples:
            rows = slice(int(dataset.offsets[sample]), int(dataset.offsets[sample + 1]))
            frame = pd.DataFrame(dataset.features[rows], columns=dataset.feature_names)
            frame["node"] = sample
            frame["vertex_id"] = dataset.vertices[rows]
            frame["score"] = dataset.scores[rows]
            frame["expert"] = np.arange(rows.stop - rows.start) == dataset.target[sample]
            frame["sample_index"] = int(dataset.sample_ids[sample])
            frames.append(frame.merge(raw, on=["sample_index", "vertex_id"], how="left"))

    data = pd.concat(frames, ignore_index=True)
    nodes = data.groupby("node")
    print(f"{nodes.ngroups} usable nodes\n\n{'rule':26} {'expert':>7} {'score ratio':>12}")

    for feature in ["est_score", "up_mass_change", "est_down", "pseudocost_score", "fractionality"]:
        chosen = data.loc[nodes[feature].idxmax()]
        best = nodes["score"].max().loc[chosen["node"]].to_numpy()
        ratio = np.where(best > 0, chosen["score"].to_numpy() / np.where(best > 0, best, 1), 1.0)
        print(f"{feature + ' (max)':26} {chosen['expert'].mean():7.3f} {ratio.mean():12.3f}")

    print(f"\n{'estimate':18} {'measured':10} {'Spearman':>9}")
    for feature, target in [("est_down", "down_gain"), ("est_up", "up_gain"),
                            ("est_score", "score"), ("pseudocost_score", "score")]:
        values = []
        for _, g in nodes:
            valid = g if target == "score" else g[g[target + "_valid"] == 1]
            if len(valid) >= 3 and valid[feature].nunique() > 1 and valid[target].nunique() > 1:
                values.append(valid[feature].rank().corr(valid[target].rank()))
        print(f"{feature:18} {target:10} {np.nanmean(values):9.3f}")

    print(f"\ncandidates dominated: {data['dominated'].mean():.3f}, "
          f"of the expert's choices: {data.loc[data['expert'], 'dominated'].mean():.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--train", required=True)
    parser.add_argument("--valid", required=True)
    parser.add_argument("--instances", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    args = parser.parse_args()

    base = {"train": load_feature_tables(args.train).with_vertex_states(args.instances),
            "valid": load_feature_tables(args.valid).with_vertex_states(args.instances)}
    extended = {k: with_estimates(v) for k, v in base.items()}

    single_feature_rules(extended["valid"])

    results = []
    for label, data in [("features", base), ("features + estimates", extended)]:
        for seed in args.seeds:
            print(f"== {label}, seed {seed}", flush=True)
            model, _ = train(data["train"], data["valid"], hidden=[32, 32], graph_layers=0,
                             bipartite_rounds=0, epochs=20, learning_rate=1e-3, batch_size=256,
                             seed=seed, device=torch.device("cpu"))
            results.append((label, seed, decision_metrics(predict(model, data["valid"]), data["valid"])))

    print("\nvalidation, best epoch of each model")
    for label, seed, m in results:
        print(f"{label:21} seed {seed}  accuracy {m['accuracy']:.3f}  top5 {m['top5']:.3f}  "
              f"score ratio {m['score_ratio']:.4f}  mean rank {m['mean_rank']:.2f}")


if __name__ == "__main__":
    main()
