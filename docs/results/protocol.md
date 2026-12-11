# Measurement protocol

How the results of [maximum independent set](mis.md) and of the [other problems](other-problems.md) were measured.

## Runs

- **One run at a time, on an otherwise idle machine** (8 cores under WSL2, SCIP 10.1.0 with SoPlex 8.1.0 and PaPILO). Times are wall-clock solving times, and the learned rule's times include its features and inference.
- **Node counts are reproducible** for a given instance, configuration and SCIP seed. Times are not: the same run can take a few percent more or less in another session. Configurations that are compared run in the same session, interleaved on each instance.
- **Instances are generated with explicit seeds**: training 1 to 60, validation 61 to 80, test 81 to 100. The larger sets use seeds 81 to 90, and their validation instances seeds 61 to 70.
- **A run during which the machine slept is discarded and made again.** SCIP measures wall-clock time, which keeps running while the WSL virtual machine is suspended. The scripts compare it with `/proc/uptime`, which stops, and set such a run aside (`runs/*.csv.suspended`); the next call makes it again.
- **Time limit 3,600 s** unless a section says otherwise. A comparison uses only the instances that both rules solved.

## Means and ratios

- **Means are shifted geometric means**: nodes shifted by 100, times by 1 s, as printed by `mis-benchmark`.
- **A ratio between two configurations is the geometric mean over the instances of the per-instance ratio**: times unshifted, nodes shifted by 100. With several SCIP seeds, the seeds of an instance are averaged in log first.
- **Intervals are 95% bootstrap intervals over the instances** (10,000 resamples, generator seed 0). They reflect the spread between instances, not between SCIP seeds.
- **What the intervals leave out.**
  - Each deployed model was trained once. Training it again with another seed moves its node counts by about 2%.
  - The larger sets have 10 instances, so their intervals are wide.
  - Many comparisons were made, and an interval that excludes 1 is not corrected for that. A gain of a few percent counts only when it holds on several sets.

## Choices made on the test instances

**The models of maximum independent set were compared on the test instances, then checked on the validation instances.** `mlp32_h2` and `mlp32_ba1` were kept among perceptrons whose test node counts differ by about as much as two training seeds (2 to 5%). On the validation instances (`EXPERIMENT=model_choice`, 1,260 runs), the other candidates against the kept model, time with 95% interval · nodes:

| Set | Settings | Erdős–Rényi: expert's samples only (`mlp32_h0`) | one on-policy round (`mlp32_h1`) |
|---|---|---|---|
| G(125, 0.1) | study | 1.06 [1.01, 1.10] · 1.13 | 0.97 [0.93, 0.99] · 0.98 |
| G(125, 0.1) | final | 1.01 [0.96, 1.06] · 1.00 | 1.01 [0.96, 1.06] · 1.01 |
| G(150, 0.083) | final | 1.04 [0.97, 1.12] · 1.03 | 1.06 [0.98, 1.13] · 1.07 |
| G(200, 0.0625) | final | 1.44 [1.32, 1.56] · 1.75 | 1.04 [0.94, 1.16] · 1.07 |

| Set | Settings | Barabási–Albert: model of Erdős–Rényi (`mlp32_h2`) | both families (`mlp32_mix1`) |
|---|---|---|---|
| BA(200, 8) | study | 0.99 [0.96, 1.03] · 1.02 | 1.02 [0.99, 1.04] · 1.12 |
| BA(200, 8) | final | 0.99 [0.95, 1.04] · 1.03 | 1.04 [1.01, 1.09] · 1.09 |
| BA(250, 8) | final | 1.09 [1.02, 1.17] · 1.18 | 1.07 [1.00, 1.15] · 1.16 |

No other candidate is faster, except `mlp32_h1` by 3% in the study settings at the training size. The choice holds. The model trained on the expert's samples alone falls behind as the graphs grow: 1.44 times slower on G(200, 0.0625). The validation instances use 3 SCIP seeds, except G(200, 0.0625), seed 0.

On set cover and the auctions, the model was chosen on the validation instances and measured once on the test; on the dominating set, the figures are those of the first model trained. The reliability parameters of the tuned `relpscost` were chosen on the validation instances too, and measured once on the test.

**The solver settings of the final configuration (clique lifting, odd-cycle cuts, no Gomory cuts) were chosen on the test instances.** They were then measured once more on instances never used for a choice (`EXPERIMENT=validation`, 600 runs):

| Set | learned, lifted / not lifted | learned, without Gomory / with | final configuration / best SCIP configuration |
|---|---|---|---|
| G(125, 0.1) | 0.79 [0.72, 0.85] | 0.84 [0.76, 0.93] | 0.44 [0.37, 0.52] |
| BA(200, 8) | 0.76 [0.72, 0.82] | 0.69 [0.60, 0.77] | 0.28 [0.24, 0.32] |
| G(150, 0.054) | 0.93 [0.85, 1.01] | 0.66 [0.53, 0.79] | 0.33 [0.25, 0.41] |
| BA(250, 6) | 0.86 [0.75, 0.98] | 0.54 [0.43, 0.65] | 0.22 [0.18, 0.27] |
| G(150, 0.083) | 0.75 [0.67, 0.83] | 0.86 [0.81, 0.90] | 0.52 [0.48, 0.56] |
| BA(250, 8) | 0.77 [0.72, 0.83] | 0.78 [0.67, 0.89] | 0.34 [0.27, 0.42] |
| BA(300, 8) | 0.80 [0.70, 0.91] | 0.95 [0.85, 1.06] | 0.45 [0.35, 0.64] |
| G(200, 0.0625) | 0.78 [0.71, 0.87] | 1.04 [0.98, 1.12] | 0.61 [0.55, 0.69] |

Every choice holds, and the gains are of the same size as on the test instances. Removing Gomory cuts is neutral on the two largest sets, as it was on the test.

## Sessions

The experiments on maximum independent set were run over several weeks. Between two sessions, the times of the same runs moved by 1 to 15%, with identical trees. For that reason, the figures compare only configurations from the same session:
- the summary session (`EXPERIMENT=summary`) for the branching rules and the density sweep;
- the final run (`EXPERIMENT=final`, 1,100 runs in 9.6 hours) for the configurations and the sizes up to G(200, 0.0625) and BA(300, 8).

The final run made again the configurations of earlier sessions: the trees were identical, the times of SCIP's configurations within 3%, and those of the learned rule 5 to 9% faster, which is the gain of the faster features.

## Exactness

- **Every solved run agrees on the optimum of its instance**, whatever the rule or the settings: 23,850 optimal runs over 880 instances and all the problems.
- **The tests compare SCIP's optimum with an enumeration** on small instances of every problem (`ctest`, 32 tests).
- **That test found a bug of SCIP 10.1.0.**
  - The combinatorial auction forbids the aggregation of variables in presolve, so that every bid keeps its own LP column.
  - With both `presolving/donotaggr` and `presolving/donotmultaggr` set, the dual presolving of set packing constraints returns wrong optima. On the benchmark sets, this happened on 2 of 60 instances, the same wrong value for every rule.
  - The chain now turns that presolving off (`constraints/setppc/dualpresolving = FALSE`). The auction runs on the test and larger instances were made again with it off, and reach the true optimum on both instances.

## Where each result comes from

`experiments/cuts/run_ablation.sh` runs the experiments on maximum independent set. Each experiment is a value of `EXPERIMENT`, and its tables are in `experiments/cuts/results/EXPERIMENT/`:

| Experiment | Section of [mis.md](mis.md) |
|---|---|
| `summary` | 2, 6 (density) |
| `headroom`, `strong_branching` | 3 |
| `clique_lifting`, `learned_oddcycle`, `tuning_learned`, `heuristics`, `node_mechanisms`, `node_gate` | 4, 8 |
| `validation`, `model_choice` | this page |
| `final` | 5, 6 |
| `relpscost_tuning` | 5 (and section 6 of [other-problems.md](other-problems.md)) |
| `larger` | 6 |
| `gasse`, `gasse_bipartite`, `gasse_calibration`, `gasse_headroom`; `gasse_lp` (`experiments/gasse/run_formulations.sh`) | 6 |
| `dimacs` (instances from `experiments/dimacs/`) | 6 |
| `time_profile`, `density_profile` | 7 |

The tables directly in `experiments/cuts/results/` are the first cut ablation (section 4). `experiments/generalization/run_benchmark.sh` measured the larger sizes in the study settings, including the graph models and strong branching on the model's candidates. `experiments/summary/mis_summary.py` and `experiments/summary/overview.py` draw the figures and write the numbers behind them to `experiments/summary/results/`.
