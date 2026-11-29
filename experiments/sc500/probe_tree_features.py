"""Offline probe of tree-state features on set cover (after Zarpellon et al. 2021).

Computes, for every sample, features of the state of the search from the
node tables of the raw samples (the same for every candidate of a node),
appends them to the feature tables, and trains the perceptron with and
without them, with two training seeds each, on the same samples and with
the same training function as ml/train_branching_model.py. Offline only.

Tree features, in SCIP's internal (minimization) space; P the primal bound
(incumbent), D the global dual bound, L the LP objective of the node, R the
LP objective of the first sample of the instance (the root):

  tree_open_nodes        log(1 + open nodes)
  tree_processed_nodes   log(1 + processed nodes)
  tree_gap               (P - D) / max(|P|, 1), 1 without incumbent
  tree_node_in_gap       (L - D) / (P - D), in [0, 1] (0 without incumbent
                         or without gap): where the node sits in the gap
  tree_closed_gap        (D - R) / (P - R), in [0, 1] (0 without incumbent):
                         share of the root gap the search has closed
  tree_lp_above_root     (L - R) / max(|R|, 1)
  tree_depth_ratio       depth / log2(2 + processed nodes)

    ~/.local/bin/uv run python experiments/sc500/probe_tree_features.py \\
        --train data/processed/features/sc500_v5/train \\
        --valid data/processed/features/sc500_v5/valid
"""
import argparse
import dataclasses
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ml"))

from branching_data import BranchingDataset, load_feature_tables, raw_samples_directory  # noqa: E402
from train_branching_model import decision_metrics, predict, train  # noqa: E402

NAMES = ["tree_open_nodes", "tree_processed_nodes", "tree_gap", "tree_node_in_gap",
         "tree_closed_gap", "tree_lp_above_root", "tree_depth_ratio"]


def tree_features(dataset: BranchingDataset) -> np.ndarray:
    """One row of tree features per sample."""
    rows = np.zeros((dataset.number_of_samples, len(NAMES)), np.float32)

    for index, name in enumerate(dataset.instance_names):
        samples = np.flatnonzero(dataset.instance == index)

        if len(samples) == 0:
            continue

        directory = raw_samples_directory(dataset.source_directories[int(dataset.source[samples[0]])])
        nodes = pd.read_csv(directory / f"{name}.sb.nodes.csv",
                            usecols=["sample_index", "node_depth", "lp_objective", "primal_bound",
                                     "primal_bound_valid", "dual_bound", "open_nodes",
                                     "processed_nodes"]).set_index("sample_index")
        root = float(nodes["lp_objective"].iloc[0])
        table = nodes.loc[dataset.sample_ids[samples]]

        primal = table["primal_bound"].to_numpy(float)
        valid = table["primal_bound_valid"].to_numpy() == 1
        dual = table["dual_bound"].to_numpy(float)
        lp = table["lp_objective"].to_numpy(float)
        processed = table["processed_nodes"].to_numpy(float)
        gap = primal - dual

        with np.errstate(divide="ignore", invalid="ignore"):
            rows[samples, 0] = np.log1p(table["open_nodes"].to_numpy(float))
            rows[samples, 1] = np.log1p(processed)
            rows[samples, 2] = np.where(valid, gap / np.maximum(np.abs(primal), 1.0), 1.0)
            rows[samples, 3] = np.where(valid & (gap > 1e-9), np.clip((lp - dual) / gap, 0, 1), 0.0)
            rows[samples, 4] = np.where(valid & (primal - root > 1e-9),
                                        np.clip((dual - root) / (primal - root), 0, 1), 0.0)
            rows[samples, 5] = (lp - root) / max(abs(root), 1.0)
            rows[samples, 6] = table["node_depth"].to_numpy(float) / np.log2(2.0 + processed)

    return rows


def with_tree_features(dataset: BranchingDataset) -> BranchingDataset:
    per_sample = tree_features(dataset)
    per_candidate = np.repeat(per_sample, dataset.lengths, axis=0)
    return dataclasses.replace(
        dataset,
        features=np.concatenate([dataset.features, per_candidate], axis=1),
        feature_names=dataset.feature_names + NAMES,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--train", required=True)
    parser.add_argument("--valid", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    args = parser.parse_args()

    base = {"train": load_feature_tables(args.train), "valid": load_feature_tables(args.valid)}
    tree = {k: with_tree_features(v) for k, v in base.items()}
    results = []

    for label, data in [("features", base), ("features + tree", tree)]:
        for seed in args.seeds:
            print(f"== {label}, seed {seed}", flush=True)
            model, _ = train(data["train"], data["valid"], hidden=[32, 32], graph_layers=0,
                             bipartite_rounds=0, epochs=20, learning_rate=1e-3, batch_size=256,
                             seed=seed, device=torch.device("cpu"))
            m = decision_metrics(predict(model, data["valid"]), data["valid"])
            results.append((label, seed, m))

    print("\nvalidation, best epoch of each model")
    for label, seed, m in results:
        print(f"{label:16} seed {seed}  accuracy {m['accuracy']:.3f}  top5 {m['top5']:.3f}  "
              f"score ratio {m['score_ratio']:.4f}  mean rank {m['mean_rank']:.2f}")


if __name__ == "__main__":
    main()
