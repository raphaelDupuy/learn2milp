"""Time and nodes of the set cover rules as a function of the number of rows.

Reads the tables of experiments/sc500/run_size_sweep.sh and writes, for each
size and rule, the shifted geometric means of time (shift 1 s) and nodes
(shift 100) and, for each learned model, the geometric mean of its
per-instance ratios to relpscost; every value with a 95% bootstrap interval
over the instances (the instances are resampled, the same ones for every
rule, so the ratios stay paired).

    ~/.local/bin/uv run python experiments/sc500/size_curve.py \\
        [--results experiments/sc500/results/sizes] [--output .../size_curve.csv]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RULES = ["relpscost", "mlp32", "mlp32_v5"]
SHIFT = {"time_seconds": 1.0, "nodes": 100.0}


def shifted_geomean(values: np.ndarray, shift: float, axis: int = -1) -> np.ndarray:
    return np.exp(np.mean(np.log(values + shift), axis=axis)) - shift


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--results", type=Path, default=root / "experiments/sc500/results/sizes")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--resamples", type=int, default=10000)
    args = parser.parse_args()
    output = args.output or args.results / "size_curve.csv"

    tables = []
    for rule in RULES:
        path = args.results / f"{rule}.csv"
        if path.exists():
            table = pd.read_csv(path)
            table["rule"] = rule
            tables.append(table)
    data = pd.concat(tables, ignore_index=True)
    data["rows"] = data["instance"].str.extract(r"_r(\d+)_").astype(int)

    rng = np.random.default_rng(0)
    records = []

    for rows, group in data.groupby("rows"):
        # Instances measured with every rule, one row per instance.
        wide = group.pivot_table(index="instance", columns="rule",
                                 values=["time_seconds", "nodes"], aggfunc="first")
        rules = [r for r in RULES if ("time_seconds", r) in wide.columns]
        wide = wide.dropna()
        n = len(wide)
        if n == 0:
            continue
        samples = rng.integers(0, n, size=(args.resamples, n))
        unsolved = group[group["status"] != "OPTIMAL"].groupby("rule").size()

        for rule in rules:
            record = {"rows": rows, "rule": rule, "instances": n,
                      "unsolved": int(unsolved.get(rule, 0))}
            for metric, shift in SHIFT.items():
                values = wide[(metric, rule)].to_numpy(float)
                boot = shifted_geomean(values[samples], shift)
                record[metric] = shifted_geomean(values, shift)
                record[f"{metric}_low"], record[f"{metric}_high"] = np.percentile(boot, [2.5, 97.5])

                if rule != "relpscost" and ("time_seconds", "relpscost") in wide.columns:
                    log_ratio = np.log(values / wide[(metric, "relpscost")].to_numpy(float))
                    boot = np.exp(log_ratio[samples].mean(axis=1))
                    record[f"{metric}_ratio"] = np.exp(log_ratio.mean())
                    low, high = np.percentile(boot, [2.5, 97.5])
                    record[f"{metric}_ratio_low"], record[f"{metric}_ratio_high"] = low, high
            records.append(record)

    curve = pd.DataFrame(records)
    curve.to_csv(output, index=False, float_format="%.6g")

    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(curve.round(3).to_string(index=False))
    print(f"\nWritten: {output}")


if __name__ == "__main__":
    main()
