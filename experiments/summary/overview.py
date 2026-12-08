"""Overview figure: the learned rule against relpscost on the four problems.

Nothing is solved here. For each problem, the script reads the timed runs of
the learned rule and of relpscost, made with the same settings, at the
training size and on larger instances (without retraining), and writes

  docs/figures/overview.{svg,pdf,png}     time of the learned rule over that of relpscost
  experiments/summary/results/overview.csv the numbers behind it

Ratios and intervals as in mis_summary.py: geometric mean over the instances
of the per-instance ratio (time unshifted, nodes shifted by 100, the seeds of
an instance averaged in log first), 95% bootstrap interval over the instances.

    ~/.local/bin/uv run --group figures python experiments/summary/overview.py
"""
import argparse

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

from mis_summary import (INK, INK_MUTED, INK_SECONDARY, RNG_SEED, ROOT, SERIES,
                         load, ratio, save, style)

CUTS = "experiments/cuts/results"

# Each row: label, then (instances, learned table, relpscost table) at the
# training size and on larger instances. A table given as (path, rule) is
# filtered on that rule.
ROWS = [
    ("Independent set, Erdős–Rényi,\ncuts at the root",
     ("G(125)", f"{CUTS}/summary/er125_learned_study.csv", f"{CUTS}/summary/er125_study.csv"),
     ("G(200)", f"{CUTS}/final/er200_learned_study.csv", f"{CUTS}/final/er200_study.csv")),
    ("Independent set, Erdős–Rényi,\ndeployed settings",
     ("G(125)", f"{CUTS}/final/er125_learned_oddcycle_cliquelifting_nogomory.csv",
      f"{CUTS}/final/er125_oddcycle_cliquelifting_nogomory.csv"),
     ("G(250)", f"{CUTS}/larger/er250_learned_oddcycle_cliquelifting_nogomory.csv",
      f"{CUTS}/larger/er250_oddcycle_cliquelifting_nogomory.csv")),
    ("Independent set, Barabási–Albert,\ncuts at the root",
     ("BA(200)", f"{CUTS}/summary/ba200_learned_study.csv", f"{CUTS}/summary/ba200_study.csv"),
     ("BA(300)", f"{CUTS}/final/ba300_learned_study.csv", f"{CUTS}/final/ba300_study.csv")),
    ("Independent set, Barabási–Albert,\ndeployed settings",
     ("BA(200)", f"{CUTS}/final/ba200_learned_oddcycle_cliquelifting_nogomory.csv",
      f"{CUTS}/final/ba200_oddcycle_cliquelifting_nogomory.csv"),
     ("BA(400)", f"{CUTS}/larger/ba400_learned_oddcycle_cliquelifting_nogomory.csv",
      f"{CUTS}/larger/ba400_oddcycle_cliquelifting_nogomory.csv")),
    ("Minimum dominating set",
     ("G(150)", ("experiments/dom_er150/results/test_mlp32.csv", "mislearned"),
      ("experiments/dom_er150/results/test_mlp32.csv", "relpscost")),
     None),
    ("Set cover",
     ("500 rows", ("experiments/sc500/results/test_final_mlp32_v5.csv", "mislearned"),
      ("experiments/sc500/results/test_final_mlp32_v5.csv", "relpscost")),
     ("1,000 rows", ("experiments/sc500/results/transfer1000_mlp32_v5_session3.csv", "mislearned"),
      ("experiments/sc500/results/transfer1000_mlp32.csv", "relpscost"))),
    ("Combinatorial auction",
     ("200 items", "experiments/ca200/results/test_mlp32.csv", "experiments/ca200/results/test_relpscost.csv"),
     ("300 items", "experiments/ca200/results/transfer300_mlp32.csv",
      "experiments/ca200/results/transfer300_relpscost.csv")),
]


def table(source):
    if isinstance(source, tuple):
        path, rule = source
        runs = load(path)
        return runs[runs["rule"] == rule]
    return load(source)


def overview_figure(output, tables, rng):
    rows = []
    for position, (label, *points) in enumerate(ROWS):
        for kind, point in zip(("training size", "larger instances"), points):
            if point is None:
                continue
            instances, learned, reference = point
            learned, reference = table(learned), table(reference)
            for column in ("time_seconds", "nodes"):
                value, low, high, n = ratio(learned, reference, column, rng)
                rows.append({"problem": label.replace("\n", " "), "position": position, "kind": kind,
                             "instances": instances, "measure": "time" if column == "time_seconds" else "nodes",
                             "ratio": value, "low": low, "high": high, "count": n})
    result = pd.DataFrame(rows)
    tables["overview"] = result.drop(columns="position")

    figure, axis = plt.subplots(figsize=(6.8, 5.6))
    axis.set_xscale("log")
    ticks = [0.25, 0.35, 0.5, 0.7, 1]
    axis.set_xticks(ticks)
    axis.set_xticklabels([f"{t:g}" for t in ticks])
    axis.minorticks_off()
    axis.set_xlim(0.25, 1.45)
    axis.axvline(1, color=INK_MUTED, linewidth=0.9, zorder=1)
    axis.grid(axis="y", visible=False)
    offsets = {"training size": -0.16, "larger instances": 0.16}
    for index, kind in enumerate(("training size", "larger instances")):
        part = result[(result["kind"] == kind) & (result["measure"] == "time")]
        y = part["position"] + offsets[kind]
        axis.errorbar(part["ratio"], y, xerr=[part["ratio"] - part["low"], part["high"] - part["ratio"]],
                      fmt="o", color=SERIES[index], markeredgecolor="white", markeredgewidth=1.0,
                      markersize=7, elinewidth=1.2, capsize=0, label=kind, zorder=3)
        for _, row in part.iterrows():
            axis.annotate(f"{row['instances']}  {row['ratio']:.2f}", (row["high"], row["position"] + offsets[kind]),
                          xytext=(5, 0), textcoords="offset points", va="center", fontsize=7.5, color=INK_SECONDARY)
    axis.set_yticks(range(len(ROWS)))
    axis.set_yticklabels([label for label, *_ in ROWS], fontsize=8.5, color=INK)
    axis.set_ylim(len(ROWS) - 0.5, -0.5)
    axis.set_xlabel("solving time, learned rule / relpscost with the same settings  (← faster)")
    axis.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=2, handletextpad=0.3)
    figure.tight_layout()
    save(figure, output, "overview")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--figures", default=ROOT / "docs/figures")
    parser.add_argument("--tables", default=ROOT / "experiments/summary/results")
    args = parser.parse_args()
    style()
    tables = {}
    overview_figure(args.figures, tables, np.random.default_rng(RNG_SEED))
    for name, result in tables.items():
        result.round(4).to_csv(f"{args.tables}/{name}.csv", index=False)
        print(result.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
