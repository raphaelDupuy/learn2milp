"""Offline probe of graph models on set cover.

Trains, on the same samples and with the same training function as
ml/train_branching_model.py:

1. mlp       the perceptron on the feature tables;
2. gcnn      the bipartite model of Gasse et al. (2019) on the free columns
             and the open rows of each node, one round of messages;
3. hybrid    the perceptron on the feature tables plus, for each candidate,
             the state the trained gcnn gives its column at the first
             usable sample of the instance (the root, or the node closest
             to it): an embedding computed once per run, as in the hybrid
             models of Gupta et al. (2020).

and prints their validation metrics. Offline only: nothing is exported, and
the C rule cannot evaluate a covering bipartite model yet.

    ~/.local/bin/uv run python experiments/sc500/probe_gcnn.py \\
        --train data/processed/features/sc500_v5/train \\
        --valid data/processed/features/sc500_v5/valid \\
        --instances data/instances/sc500
"""
import argparse
import dataclasses
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ml"))

from branching_data import BranchingDataset, load_feature_tables  # noqa: E402
from train_branching_model import (  # noqa: E402
    BipartiteScorer, decision_metrics, predict, train,
)


def column_states(model: BipartiteScorer, dataset: BranchingDataset, sample: int) -> tuple[np.ndarray, np.ndarray]:
    """Columns of the free vertices of a sample, and the state the model
    gives each of them after its message rounds."""
    batch = dataset.bipartite_batch(np.array([sample]))
    device = model.mean.device

    def tensor(array: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(array).to(device)

    with torch.no_grad():
        features = (tensor(batch.candidate_features) - model.mean) / model.std
        features = features * tensor(batch.is_candidate).unsqueeze(1).to(features.dtype)
        v = torch.cat([features, (tensor(batch.vertex_inputs) - model.vertex_mean) / model.vertex_std], 1)
        c = (tensor(batch.constraint_inputs) - model.constraint_mean) / model.constraint_std

        for layer in model.vertex:
            v = torch.relu(layer(v))

        for layer in model.constraint:
            c = torch.relu(layer(c))

        incident_vertex = tensor(batch.incidence_vertex)
        incident_constraint = tensor(batch.incidence_constraint)
        degree = torch.bincount(incident_vertex, minlength=len(v)).clamp(min=1).unsqueeze(1).to(v.dtype)
        constraint_degree = tensor(batch.constraint_degree).unsqueeze(1).to(c.dtype)

        for layer in model.messages:
            if layer.direction == "to_constraints":
                c = layer(c, v, incident_constraint, incident_vertex, constraint_degree)
            else:
                v = layer(v, c, incident_vertex, incident_constraint, degree)

    assert dataset.states is not None and dataset.state_offsets is not None
    states = dataset.states[dataset.state_offsets[sample] : dataset.state_offsets[sample + 1]]
    free_columns = np.flatnonzero((states >= 2) & (states <= 4))
    return free_columns, v.cpu().numpy()


def with_root_embeddings(model: BipartiteScorer, dataset: BranchingDataset) -> BranchingDataset:
    """The dataset with, appended to every candidate, the state of its
    column at the first usable sample of its instance (0 if the column was
    not free there)."""
    width = model.output.in_features
    extra = np.zeros((dataset.number_of_candidates, width), np.float32)

    for index in range(len(dataset.instance_names)):
        samples = np.flatnonzero(dataset.instance == index)

        if len(samples) == 0:
            continue

        first = samples[np.argmin(dataset.sample_ids[samples])]
        columns, states = column_states(model, dataset, int(first))
        table = np.zeros((int(dataset.state_offsets[first + 1] - dataset.state_offsets[first]), width), np.float32)
        table[columns] = states

        for sample in samples:
            rows = slice(int(dataset.offsets[sample]), int(dataset.offsets[sample + 1]))
            extra[rows] = table[dataset.vertices[rows]]

    return dataclasses.replace(
        dataset,
        features=np.concatenate([dataset.features, extra], axis=1),
        feature_names=dataset.feature_names + [f"root_state_{k}" for k in range(width)],
    )


def report(name: str, model: torch.nn.Module, valid: BranchingDataset) -> None:
    m = decision_metrics(predict(model, valid), valid)
    print(f"{name:8} accuracy {m['accuracy']:.3f}  top5 {m['top5']:.3f}  "
          f"score ratio {m['score_ratio']:.4f}  mean rank {m['mean_rank']:.2f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--train", required=True)
    parser.add_argument("--valid", required=True)
    parser.add_argument("--instances", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cpu")
    train_set = load_feature_tables(args.train).with_vertex_states(args.instances)
    valid_set = load_feature_tables(args.valid).with_vertex_states(args.instances)
    common = dict(graph_layers=0, epochs=args.epochs, learning_rate=1e-3, batch_size=256,
                  seed=args.seed, device=device)

    print("== mlp", flush=True)
    mlp, _ = train(train_set, valid_set, hidden=[32, 32], bipartite_rounds=0, **common)

    print("== gcnn", flush=True)
    gcnn, _ = train(train_set, valid_set, hidden=[32], bipartite_rounds=1, **common)
    gcnn.eval()

    print("== hybrid", flush=True)
    hybrid_train = with_root_embeddings(gcnn, train_set)
    hybrid_valid = with_root_embeddings(gcnn, valid_set)
    hybrid, _ = train(hybrid_train, hybrid_valid, hidden=[32, 32], bipartite_rounds=0, **common)

    print("\nvalidation, best epoch of each model")
    report("mlp", mlp, valid_set)
    report("gcnn", gcnn, valid_set)
    report("hybrid", hybrid, hybrid_valid)


if __name__ == "__main__":
    main()
