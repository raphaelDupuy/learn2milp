"""Summary figures and tables of maximum independent set.

Nothing is solved here: the script reads the tables of two sessions of
experiments/cuts/run_ablation.sh, the final run (EXPERIMENT=final) and the
summary session (EXPERIMENT=summary: the rules on the test sets, 3 SCIP
seeds, and the density sweep), and the expert runs of the test sets, and
writes

  docs/figures/mis_rules.{svg,pdf,png}    branching rules at the training sizes
  docs/figures/mis_size.{svg,pdf,png}     learned rule against relpscost along the size
  docs/figures/mis_configs.{svg,pdf,png}  configurations against SCIP as shipped
  docs/figures/mis_density.{svg,pdf,png}  learned rule against relpscost along the density
  docs/figures/mis_ml_cost.{svg,pdf,png}  share of the time spent in features and inference
  experiments/summary/results/*.csv       the numbers behind each figure

The experts (seed 0) were not run again: their trees are the same in every
session, and their times, compared with relpscost in the summary session,
may be off by the few percent that separate two sessions.

Ratios are geometric means over the instances of the per-instance ratio (time
unshifted, nodes shifted by 100), the seeds of an instance averaged in log
first; intervals are 95% bootstrap intervals over the instances.

    ~/.local/bin/uv run --group figures python experiments/summary/mis_summary.py
"""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
NODE_SHIFT = 100
BOOTSTRAP = 10000
RNG_SEED = 0

# Reference palette (dataviz skill, light mode), slots in fixed order.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#8a8985"
GRID = "#e4e3df"

FAMILIES = {
    "er": "Erdős–Rényi",
    "ba": "Barabási–Albert",
}

# Sets of the final run (experiments/cuts/results/final): name, family, vertices.
FINAL_SETS = [
    ("er125", "er", 125, "G(125, 0.1)"),
    ("er150", "er", 150, "G(150, 0.083)"),
    ("er200", "er", 200, "G(200, 0.0625)"),
    ("ba200", "ba", 200, "BA(200, 8)"),
    ("ba250", "ba", 250, "BA(250, 8)"),
    ("ba300", "ba", 300, "BA(300, 8)"),
]


def style():
    plt.rcParams.update({
        "font.size": 9,
        "axes.edgecolor": INK_MUTED,
        "axes.labelcolor": INK_SECONDARY,
        "axes.titlesize": 9.5,
        "axes.titlecolor": INK,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "lines.linewidth": 1.6,
        "lines.markersize": 5.5,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })


def load(path):
    table = pd.read_csv(ROOT / path)
    return table[table["solved"] == 1]


def per_instance_logs(test, reference, column):
    """Log ratio per instance (seeds averaged in log), on the pairs both solved."""
    shift = NODE_SHIFT if column == "nodes" else 0
    keys = ["instance", "seed"]
    pairs = test[keys + [column]].merge(reference[keys + [column]], on=keys, suffixes=("", "_ref"))
    if pairs.empty:
        raise ValueError("no common runs")
    logs = np.log(pairs[column] + shift) - np.log(pairs[column + "_ref"] + shift)
    return logs.groupby(pairs["instance"]).mean().to_numpy()


def ratio(test, reference, column, rng):
    """Geometric mean ratio and 95% bootstrap interval."""
    logs = per_instance_logs(test, reference, column)
    n = len(logs)
    means = logs[rng.integers(0, n, size=(BOOTSTRAP, n))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return math.exp(logs.mean()), math.exp(low), math.exp(high), n


def shifted_geomean(values, shift):
    return float(np.exp(np.log(np.asarray(values, dtype=float) + shift).mean()) - shift)


def save(figure, output, name):
    for extension in ("svg", "pdf"):
        figure.savefig(output / f"{name}.{extension}", bbox_inches="tight")
    figure.savefig(output / f"{name}.png", bbox_inches="tight", dpi=160)
    plt.close(figure)


def log_ratio_axis(axis, ticks):
    axis.set_yscale("log")
    axis.set_yticks(ticks)
    axis.set_yticklabels([f"{t:g}" for t in ticks])
    axis.minorticks_off()
    axis.axhline(1, color=INK_MUTED, linewidth=0.9, zorder=1)


# --- Branching rules at the training sizes (study settings) -----------------

SUMMARY = "experiments/cuts/results/summary"

RULES = {
    "er": {
        "title": "Erdős–Rényi G(125, 0.1)",
        "reference": f"{SUMMARY}/er125_study.csv",
        "rules": [
            ("pscost", f"{SUMMARY}/er125_pscost.csv", "pscost", "solver"),
            ("SCIP, default settings", f"{SUMMARY}/er125_default.csv", "relpscost", "solver"),
            ("full strong branching (expert)", "experiments/er125_p01/results/test_expert.csv", "misfullstrong", "solver"),
            ("expert without pruning", "experiments/er125_p01/results/test_expert_nocutoff.csv", "misfullstrong_nocutoff", "solver"),
            ("MLP", f"{SUMMARY}/er125_learned_study.csv", "mislearned", "learned"),
            ("GNN", f"{SUMMARY}/er125_gnn_study.csv", "mislearned", "learned"),
        ],
    },
    "ba": {
        "title": "Barabási–Albert BA(200, 8)",
        "reference": f"{SUMMARY}/ba200_study.csv",
        "rules": [
            ("pscost", f"{SUMMARY}/ba200_pscost.csv", "pscost", "solver"),
            ("SCIP, default settings", f"{SUMMARY}/ba200_default.csv", "relpscost", "solver"),
            ("full strong branching (expert)", "experiments/ba200_k8/results/test_expert.csv", "misfullstrong", "solver"),
            ("expert without pruning", "experiments/ba200_k8/results/test_expert_nocutoff.csv", "misfullstrong_nocutoff", "solver"),
            ("MLP", f"{SUMMARY}/ba200_learned_study.csv", "mislearned", "learned"),
            ("GNN", f"{SUMMARY}/ba200_gnn_study.csv", "mislearned", "learned"),
            ("GCNN (Gasse et al.)", f"{SUMMARY}/ba200_gcnn_study.csv", "mislearned", "learned"),
        ],
    },
}


# Label offsets (points) and alignment, per family, so that the names of
# close points do not collide.
LABELS = {
    "er": {
        "pscost": (6, 4, "left"),
        "SCIP, default settings": (6, -10, "left"),
        "full strong branching (expert)": (-6, -11, "right"),
        "expert without pruning": (-6, 5, "right"),
        "MLP": (6, -9, "left"),
        "GNN": (6, 4, "left"),
    },
    "ba": {
        "pscost": (6, 4, "left"),
        "SCIP, default settings": (-6, -11, "right"),
        "full strong branching (expert)": (-11, -4, "right"),
        "expert without pruning": (-8, 4, "right"),
        "MLP": (6, -11, "left"),
        "GNN": (-6, 5, "right"),
        "GCNN (Gasse et al.)": (6, 6, "left"),
    },
}


def rules_figure(output, tables, rng):
    rows = []
    for family, spec in RULES.items():
        reference_all = load(spec["reference"])
        reference = reference_all[reference_all["rule"] == "relpscost"]
        for name, path, rule, kind in spec["rules"]:
            runs = load(path)
            test = runs[runs["rule"] == rule]
            time = ratio(test, reference, "time_seconds", rng)
            nodes = ratio(test, reference, "nodes", rng)
            rows.append({
                "family": family, "rule": name, "kind": kind, "instances": time[3],
                "seeds": test["seed"].nunique(),
                "time_ratio": time[0], "time_low": time[1], "time_high": time[2],
                "node_ratio": nodes[0], "node_low": nodes[1], "node_high": nodes[2],
                "nodes_sgm": shifted_geomean(test["nodes"], NODE_SHIFT),
                "seconds_sgm": shifted_geomean(test["time_seconds"], 1),
            })
    table = pd.DataFrame(rows)
    tables["mis_rules"] = table

    figure, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), sharey=True)
    for axis, (family, spec) in zip(axes, RULES.items()):
        part = table[table["family"] == family]
        axis.axhline(1, color=INK_MUTED, linewidth=0.9, zorder=1)
        axis.axvline(1, color=INK_MUTED, linewidth=0.9, zorder=1)
        axis.scatter([1], [1], s=36, color="white", edgecolor=INK, linewidth=1.2, zorder=3)
        axis.annotate("relpscost", (1, 1), xytext=(6, 4), textcoords="offset points",
                      color=INK, fontsize=8.5)
        for _, row in part.iterrows():
            color = SERIES[0] if row["kind"] == "learned" else INK_SECONDARY
            axis.errorbar(row["time_ratio"], row["node_ratio"],
                          xerr=[[row["time_ratio"] - row["time_low"]], [row["time_high"] - row["time_ratio"]]],
                          yerr=[[row["node_ratio"] - row["node_low"]], [row["node_high"] - row["node_ratio"]]],
                          fmt="o", color=color, markeredgecolor="white", markeredgewidth=1.0,
                          markersize=7, elinewidth=0.9, capsize=0, zorder=4)
            dx, dy, align = LABELS[family][row["rule"]]
            axis.annotate(row["rule"], (row["time_ratio"], row["node_ratio"]), xytext=(dx, dy),
                          textcoords="offset points", fontsize=8.5, color=INK, ha=align)
        axis.set_xscale("log")
        axis.set_yscale("log")
        xticks = [0.5, 1, 2, 5, 10, 20, 50]
        axis.set_xticks(xticks)
        axis.set_xticklabels([f"{t:g}" for t in xticks])
        yticks = [0.25, 0.5, 1, 2, 4]
        axis.set_yticks(yticks)
        axis.set_yticklabels([f"{t:g}" for t in yticks])
        axis.minorticks_off()
        axis.set_xlim(0.35, 75)
        axis.set_ylim(0.2, 4.8)
        axis.set_title(spec["title"])
        axis.set_xlabel("time / relpscost")
    axes[0].set_ylabel("nodes / relpscost")
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=SERIES[0], markersize=7, label="learned rule"),
        plt.Line2D([], [], marker="o", linestyle="", color=INK_SECONDARY, markersize=7, label="SCIP rule or setting"),
    ]
    figure.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.04))
    figure.tight_layout()
    save(figure, output, "mis_rules")


# --- Final run: size curves and configurations ------------------------------

FINAL = "experiments/cuts/results/final"


def final_table(name, config):
    return load(f"{FINAL}/{name}_{config}.csv")


def size_figure(output, tables, rng):
    settings = [
        ("study settings", "learned_study", "study"),
        ("deployed settings", "learned_oddcycle_cliquelifting_nogomory", "oddcycle_cliquelifting_nogomory"),
    ]
    rows = []
    for name, family, vertices, label in FINAL_SETS:
        for setting, learned, reference in settings:
            test, ref = final_table(name, learned), final_table(name, reference)
            for column in ("time_seconds", "nodes"):
                value, low, high, n = ratio(test, ref, column, rng)
                rows.append({"set": label, "family": family, "vertices": vertices, "settings": setting,
                             "measure": "time" if column == "time_seconds" else "nodes",
                             "ratio": value, "low": low, "high": high, "instances": n})
    table = pd.DataFrame(rows)
    tables["mis_size"] = table

    figure, axes = plt.subplots(2, 2, figsize=(8.4, 5.6), sharey="row")
    for column, family in enumerate(FAMILIES):
        for row, measure in enumerate(("time", "nodes")):
            axis = axes[row][column]
            log_ratio_axis(axis, [0.25, 0.5, 1, 2] if measure == "nodes" else [0.25, 0.5, 1])
            for index, (setting, _, _) in enumerate(settings):
                part = table[(table["family"] == family) & (table["measure"] == measure)
                             & (table["settings"] == setting)].sort_values("vertices")
                color = SERIES[index]
                axis.fill_between(part["vertices"], part["low"], part["high"], color=color, alpha=0.14, linewidth=0)
                axis.plot(part["vertices"], part["ratio"], marker="o", color=color, label=setting,
                          markeredgecolor="white", markeredgewidth=1.0, markersize=7)
            vertices = [v for _, f, v, _ in FINAL_SETS if f == family]
            axis.set_xticks(vertices)
            axis.set_xticklabels([str(v) for v in vertices])
            axis.set_xlim(vertices[0] - 0.08 * (vertices[-1] - vertices[0]),
                          vertices[-1] + 0.08 * (vertices[-1] - vertices[0]))
            if row == 0:
                axis.set_title(FAMILIES[family])
                axis.set_ylim(0.2, 1.2)
            else:
                axis.set_xlabel("vertices")
                axis.set_ylim(0.3, 2.2)
        axes[0][0].set_ylabel("time, learned / relpscost")
        axes[1][0].set_ylabel("nodes, learned / relpscost")
    handles, labels = axes[0][0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.03))
    figure.tight_layout()
    save(figure, output, "mis_size")


CONFIGS = [
    ("relpscost, study settings", "study"),
    ("relpscost, best SCIP settings", "oddcycle_cliquelifting"),
    ("learned, study settings", "learned_study"),
    ("learned, deployed settings", "learned_oddcycle_cliquelifting_nogomory"),
]


def configs_figure(output, tables, rng):
    rows = []
    for name, family, vertices, label in FINAL_SETS:
        reference = final_table(name, "default")
        for config_label, config in CONFIGS:
            value, low, high, n = ratio(final_table(name, config), reference, "time_seconds", rng)
            rows.append({"set": label, "family": family, "vertices": vertices, "config": config_label,
                         "ratio": value, "low": low, "high": high, "instances": n})
    table = pd.DataFrame(rows)
    tables["mis_configs"] = table

    figure, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), sharey=True)
    for axis, family in zip(axes, FAMILIES):
        log_ratio_axis(axis, [0.125, 0.25, 0.5, 1])
        for index, (config_label, _) in enumerate(CONFIGS):
            part = table[(table["family"] == family) & (table["config"] == config_label)].sort_values("vertices")
            axis.plot(part["vertices"], part["ratio"], marker="o", color=SERIES[index], label=config_label,
                      markeredgecolor="white", markeredgewidth=1.0, markersize=7)
            axis.vlines(part["vertices"], part["low"], part["high"], color=SERIES[index], linewidth=0.9)
        vertices = [v for _, f, v, _ in FINAL_SETS if f == family]
        axis.set_xticks(vertices)
        axis.set_xticklabels([str(v) for v in vertices])
        axis.set_xlim(vertices[0] - 0.08 * (vertices[-1] - vertices[0]),
                      vertices[-1] + 0.08 * (vertices[-1] - vertices[0]))
        axis.set_ylim(0.1, 1.4)
        axis.set_title(FAMILIES[family])
        axis.set_xlabel("vertices")
        axis.annotate("SCIP as shipped", (vertices[0], 1), xytext=(0, 4), textcoords="offset points",
                      fontsize=8, color=INK_SECONDARY)
    axes[0].set_ylabel("time / SCIP as shipped")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.06))
    figure.tight_layout()
    save(figure, output, "mis_configs")


def ml_cost_figure(output, tables):
    rows = []
    for name, family, vertices, label in FINAL_SETS:
        runs = final_table(name, "learned_oddcycle_cliquelifting_nogomory")
        rows.append({
            "set": label, "family": family, "vertices": vertices,
            "features_share": float((runs["features_seconds"] / runs["time_seconds"]).mean()),
            "inference_share": float((runs["inference_seconds"] / runs["time_seconds"]).mean()),
            "ml_ms_per_node": float(((runs["features_seconds"] + runs["inference_seconds"])
                                     / runs["nodes"]).mean() * 1000),
            "ms_per_node": float((runs["time_seconds"] / runs["nodes"]).mean() * 1000),
        })
    table = pd.DataFrame(rows)
    tables["mis_ml_cost"] = table

    figure, axes = plt.subplots(1, 2, figsize=(8.4, 3.2), sharey=True)
    for axis, family in zip(axes, FAMILIES):
        part = table[table["family"] == family].sort_values("vertices")
        x = np.arange(len(part))
        features = part["features_share"].to_numpy() * 100
        inference = part["inference_share"].to_numpy() * 100
        axis.bar(x, features, width=0.5, color=SERIES[0], label="features", zorder=3)
        axis.bar(x, inference, width=0.5, bottom=features, color=SERIES[1], label="inference",
                 edgecolor="white", linewidth=1.0, zorder=3)
        for xi, total in zip(x, features + inference):
            axis.annotate(f"{total:.1f}%", (xi, total), xytext=(0, 3), textcoords="offset points",
                          ha="center", fontsize=8.5, color=INK)
        axis.set_xticks(x)
        axis.set_xticklabels(part["set"])
        axis.grid(axis="x", visible=False)
        axis.set_title(FAMILIES[family])
    axes[0].set_ylabel("share of the solving time (%)")
    axes[0].set_ylim(0, 6)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06))
    figure.tight_layout()
    save(figure, output, "mis_ml_cost")


# --- Density sweep -----------------------------------------------------------

DENSITY = SUMMARY
DENSITY_SETS = {
    "er": ["er150_d6", "er150_d8", "er150_d10", "er150", "er150_d14", "er150_d17", "er150_d20"],
    "ba": ["ba250_k4", "ba250_k6", "ba250", "ba250_k10", "ba250_k12"],
}
DENSITY_TITLES = {"er": "G(150, p)", "ba": "BA(250, k)"}


def density_figure(output, tables, rng):
    rows = []
    for family, names in DENSITY_SETS.items():
        for name in names:
            test = load(f"{DENSITY}/{name}_learned_oddcycle_cliquelifting.csv")
            reference = load(f"{DENSITY}/{name}_oddcycle_cliquelifting.csv")
            degree = float((2 * test["m"] / test["n"]).mean())
            for column in ("time_seconds", "nodes"):
                value, low, high, n = ratio(test, reference, column, rng)
                rows.append({"set": name, "family": family, "mean_degree": degree,
                             "measure": "time" if column == "time_seconds" else "nodes",
                             "ratio": value, "low": low, "high": high, "instances": n,
                             "relpscost_seconds_sgm": shifted_geomean(reference["time_seconds"], 1)})
    table = pd.DataFrame(rows)
    tables["mis_density"] = table

    figure, axis = plt.subplots(figsize=(5.4, 3.6))
    log_ratio_axis(axis, [0.25, 0.5, 1])
    for index, family in enumerate(FAMILIES):
        part = table[(table["family"] == family) & (table["measure"] == "time")].sort_values("mean_degree")
        color = SERIES[index]
        axis.fill_between(part["mean_degree"], part["low"], part["high"], color=color, alpha=0.14, linewidth=0)
        axis.plot(part["mean_degree"], part["ratio"], marker="o", color=color,
                  label=f"{FAMILIES[family]} {DENSITY_TITLES[family]}",
                  markeredgecolor="white", markeredgewidth=1.0, markersize=7)
    root = table[(table["set"] == "ba250_k4") & (table["measure"] == "time")].iloc[0]
    axis.annotate("solved at the root", (root["mean_degree"], root["ratio"]), xytext=(8, 2),
                  textcoords="offset points", fontsize=8, color=INK_SECONDARY)
    axis.set_ylim(0.15, 1.4)
    axis.set_xticks(range(6, 24, 2))
    axis.set_xlabel("mean degree")
    axis.set_ylabel("time, learned / relpscost")
    axis.legend(loc="lower right")
    figure.tight_layout()
    save(figure, output, "mis_density")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--figures", type=Path, default=ROOT / "docs/figures")
    parser.add_argument("--tables", type=Path, default=ROOT / "experiments/summary/results")
    args = parser.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)
    args.tables.mkdir(parents=True, exist_ok=True)
    style()
    rng = np.random.default_rng(RNG_SEED)
    tables = {}
    rules_figure(args.figures, tables, rng)
    size_figure(args.figures, tables, rng)
    configs_figure(args.figures, tables, rng)
    density_figure(args.figures, tables, rng)
    ml_cost_figure(args.figures, tables)
    pd.set_option("display.width", 200)
    for name, table in tables.items():
        table.round(4).to_csv(args.tables / f"{name}.csv", index=False)
        print(f"== {name}")
        print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
