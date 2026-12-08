"""Split the DIMACS instances by the screening run of relpscost.

The screening solves every instance of data/instances/dimacs/all once with
relpscost in the final configuration, with a limit of 60 s:

    cmake-build-release/mis-benchmark --instances data/instances/dimacs/all \\
        --rules relpscost --settings default \\
        --parameters experiments/cuts/settings/oddcycle_cliquelifting_nogomory.set \\
        --time-limit 60 --seeds 0 --output experiments/dimacs/results/screen_relpscost_60s.csv

This script links the instances it solved into data/instances/dimacs/easy
and the others into data/instances/dimacs/hard, and writes
data/instances/dimacs/hard_order.txt, the hard instances from the smallest
gap left at 60 s to the largest, for INSTANCE_ORDER of run_ablation.sh.

    python3 experiments/dimacs/split_instances.py
"""
import csv
import os

DIMACS = "data/instances/dimacs"
SCREEN = "experiments/dimacs/results/screen_relpscost_60s.csv"


def main():
    runs = list(csv.DictReader(open(SCREEN)))
    for tier in ("easy", "hard"):
        os.makedirs(f"{DIMACS}/{tier}", exist_ok=True)
        for name in os.listdir(f"{DIMACS}/{tier}"):
            os.remove(f"{DIMACS}/{tier}/{name}")
    hard = []
    for run in runs:
        tier = "easy" if run["status"] == "OPTIMAL" else "hard"
        for suffix in ("", ".meta"):
            os.symlink(f"../all/{run['instance']}{suffix}", f"{DIMACS}/{tier}/{run['instance']}{suffix}")
        if tier == "hard":
            primal, dual = float(run["primal_bound"]), float(run["dual_bound"])
            hard.append(((dual - primal) / max(primal, 1), run["instance"]))
    hard.sort()
    with open(f"{DIMACS}/hard_order.txt", "w") as f:
        f.writelines(f"{name}\n" for _, name in hard)
    easy = [r for r in runs if r["status"] == "OPTIMAL"]
    print(f"easy: {len(easy)} ({sum(int(r['nodes']) <= 1 for r in easy)} solved at the root), "
          f"{sum(float(r['time_seconds']) for r in easy):.0f} s in all")
    print(f"hard: {len(hard)}")
    for gap, name in hard:
        print(f"  {name:28s} gap {100 * gap:6.1f}%")


if __name__ == "__main__":
    main()
