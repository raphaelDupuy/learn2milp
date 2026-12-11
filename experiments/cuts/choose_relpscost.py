"""Choose the reliability parameters of relpscost on the validation instances.

Reads the tables of EXPERIMENT=relpscost_tuning of run_ablation.sh: the
configurations whose name starts with the prefix (default relpscost_, the
variants of settings/relpscost/ in the final configuration) and the
reference, relpscost with SCIP's parameters (default
oddcycle_cliquelifting_nogomory), on the validation sets of a family. For
each configuration, prints its time over that of the reference: geometric
mean over the instances of the per-instance ratio, the seeds of an instance
averaged in log, on the runs both solved. The last line is the configuration
with the smallest ratio, or the reference if none is below 1.

    python3 experiments/cuts/choose_relpscost.py er125_valid er150_valid
    python3 experiments/cuts/choose_relpscost.py --reference study --prefix study_rps_ sc500_valid
"""
import argparse
import csv
import glob
import math
import os
import sys
from collections import defaultdict

RESULTS = "experiments/cuts/results/relpscost_tuning"
REFERENCE = "oddcycle_cliquelifting_nogomory"


def times(path):
    if not os.path.exists(path):
        return {}
    return {(row["instance"], row["seed"]): float(row["time_seconds"])
            for row in csv.DictReader(open(path)) if row["status"] == "OPTIMAL"}


def main(sets, reference_name=REFERENCE, prefix="relpscost_"):
    configs = sorted({os.path.basename(path)[len(s) + 1:-4]
                      for s in sets for path in glob.glob(f"{RESULTS}/{s}_{prefix}*.csv")})
    best, best_ratio = reference_name, 1.0
    for config in configs:
        logs, unsolved = defaultdict(list), 0
        for s in sets:
            reference = times(f"{RESULTS}/{s}_{reference_name}.csv")
            tested = times(f"{RESULTS}/{s}_{config}.csv")
            for key, seconds in reference.items():
                if key in tested:
                    logs[(s, key[0])].append(math.log(tested[key] / seconds))
                else:
                    unsolved += 1
        if not logs:
            continue
        per_instance = [sum(v) / len(v) for v in logs.values()]
        ratio = math.exp(sum(per_instance) / len(per_instance))
        print(f"{config:24s} {ratio:5.2f}  ({len(per_instance)} instances, {unsolved} runs not solved)")
        if ratio < best_ratio:
            best, best_ratio = config, ratio
    print(best)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("sets", nargs="+")
    parser.add_argument("--reference", default=REFERENCE)
    parser.add_argument("--prefix", default="relpscost_")
    arguments = parser.parse_args()
    main(arguments.sets, arguments.reference, arguments.prefix)
