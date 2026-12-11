# Other problems

The chain built for maximum independent set ([results](mis.md), [method](../method.md)) carried over to three more problems: the minimum dominating set, set cover and combinatorial auctions. A fourth, the job shop, stopped at a pilot. The settings are the study settings of maximum independent set: presolve on, no restarts, cuts at the root only.

- **On every problem where it was trained, the learned rule is faster than `relpscost` on every test instance.** It takes 0.47 to 0.56 of its time at the training size.
- **The lead shrinks on larger instances without retraining, as on maximum independent set**: 0.58 on set cover with twice the rows, 0.67 on auctions with 1.5 times the items.
- **Tuning `relpscost` does not close the gap.** Its best parameters, chosen on the validation instances, take 0.79 to 0.99 of its time, and the learned rule takes 0.51 to 0.73 of the time of the tuned `relpscost`.
- **The features had to follow the constraints.** Features of the graph were enough for the dominating set. Set cover needed features of the covering rows of each column, auctions features of the packing rows of each bid.
- **A problem is worth the chain only if the expert's choices keep their lead when the optimum is given first.** The job shop failed that test: what its MILP lacks is propagation and a primal heuristic, not branching choices.

| Problem | Training size | Test: time / `relpscost` | nodes | Larger instances: time | Perfect imitation / learned, nodes |
|---|---|---|---|---|---|
| Dominating set | G(150, 0.067) | 0.48 | 0.69 | | 0.80 (seed 0) |
| Set cover | 500 rows × 1,000 columns | 0.56 | 1.47 | 0.58 (1,000 rows) | 0.87 |
| Combinatorial auctions | 200 items × 1,000 bids | 0.55 | 0.94 | 0.67 (300 × 1,500) | |

Ratios are geometric means of the per-instance ratios, test instances, 3 SCIP seeds ([protocol](protocol.md)).

## 1. Choosing a problem

**The test.** Before collecting any data, a pilot solves 20 instances with `relpscost` and with the expert's choices alone, without its pruning (`vanillafullstrong`), twice: from scratch, and with the optimum given as the first solution. The expert's lead must survive the second run. A lead that disappears there came from finding good solutions sooner, which a branching rule trained on the proof does not learn.

**The margins of the pilots were optimistic.** The pilots ran `vanillafullstrong` with its default `idempotent = FALSE`, which lets strong branching fix variables and update statistics. The collection expert works with `idempotent = TRUE`, as a rule without strong branching would. Measured again that way, with the optimum given first, the expert's choices explore:

| Problem | Pilot | Measured again |
|---|---|---|
| Dominating set, G(150, 0.067) | 0.35 of the nodes of `relpscost` | 0.56 |
| Set cover, 1,000 rows | 0.24 (7 easy instances) | 0.44 (17 instances, 7,200 s) |
| Combinatorial auctions, 200 × 1,000 | 0.29 | 0.75 on the instances with at least 100 nodes |

Every problem kept a margin, smaller than the pilot said. On auctions, the expert's choices alone are worse than `relpscost` on the easiest instances, where the strong branching of `relpscost` at the root closes the tree in 7 to 35 nodes.

**Problem sizes.** Each training size was chosen so that `relpscost` needs hundreds to thousands of nodes. At 100 items and 500 bids, the training size of Gasse et al. (2019) for auctions, `relpscost` needs 11 nodes, and there is nothing to learn.

Measured with `experiments/jssp/pilot/`, `experiments/covering/run_pilot.sh` and `run_pilot_long.sh`, and `experiments/auction/run_pilot.sh`.

## 2. Job shop: nothing to learn in the branching

The job shop was chosen for the opposite regime of maximum independent set: in its disjunctive formulation with big-M constraints, the LP bound is weak. Instances follow Taillard's generator (`jssp-generator`).

- **The first margin came from the primal side.** On 10×10 instances, the choices of full strong branching explored about half the nodes of `relpscost`. Given the optimum first, they explore as many (ratio 1.02).
- **A tabu search gives almost the optimum.** Started from its schedules (10 s, N5 neighbourhood), SCIP explores 1,960 nodes against 1,843 from the optimum.
- **A complete model leaves nothing to branch on.** With integer start times and one `cumulative` constraint per machine, which propagates the orders that the big-M rows miss, SCIP solves 10×10 instances in about ten nodes. Full strong branching gains nothing more.
- **On 15×15 instances, the bound limits the search.** No rule solves 15 of the 20 instances in 900 s, and the gaps are the same for every rule (11 to 13%).

No data was collected. What the MILP lacks on this problem is the propagation of constraint programming and a primal heuristic, both classical.

## 3. Dominating set

**The problem.** The fewest vertices such that every vertex is chosen or has a chosen neighbour, on the same Erdős–Rényi graphs as maximum independent set, G(150, 0.067). The collector, the 44 features and the learned rule serve it unchanged (`--problem dominating`, `experiments/dom_er150/`).

**The learned rule takes 0.48 of the time of `relpscost` and explores 0.69 of its nodes**, on all 60 test runs. Both gains are larger than on maximum independent set in the same settings.

| Test, 3 SCIP seeds | Nodes | Seconds | Time ratio | Node ratio |
|---|---|---|---|---|
| `relpscost` | 2,033 | 5.9 | 1 | 1 |
| learned rule | 1,377 | 3.0 | 0.48 | 0.69 |
| learned rule, one on-policy round | 1,315 | 3.0 | 0.47 | 0.66 |

- **Against `pscost`**, the learned rule takes 0.58 of the time and explores 0.46 of the nodes.
- **With SCIP's default settings**, it takes 0.41 of the time of `relpscost`.
- **One on-policy round changes nothing measurable** (4% of the nodes, within the noise). The model trained on the expert's samples alone is already close to the expert: a perfect imitation would explore 0.80 of its nodes on seed 0, against 0.70 on maximum independent set.
- **The covering features of set cover (section 4) also help here**: 9% fewer nodes and 8% less time on the validation instances.

## 4. Set cover

**The problem.** The generator of Gasse et al. (2019): 1,000 columns, density 0.05, costs 1 to 100, 500 rows for training, 1,000 rows for the transfer (`--problem setcover`, `experiments/sc500/`). There are no edges, so the features of the graph are constant. The features of the covering rows describe each column through its rows ([method](../method.md#1-features)).

**What made it work are features of the covering rows.** Chosen on the validation instances:

| Validation, 3 SCIP seeds | Features | Nodes | Time / `relpscost` |
|---|---|---|---|
| `relpscost` | | 85 | 1 |
| graph features only | 44 | 310 | 0.68 |
| + covering rows | 58 | 169 | 0.58 |
| + first-order estimates of the two children | 67 | 158 | 0.57 |

Without the covering features, the trees are 1.8 times larger. The estimates of the children follow the gains of strong branching closely (per-node rank correlation 0.9). They remove 5 to 10% of the nodes at every size, but only 1 to 4% of the time, since they cost more per node.

**The learned rule takes 0.56 of the time of `relpscost` on the test, and 0.58 at 1,000 rows**, faster on every run. Along the size, from 400 to 1,000 rows (30 new instances each), it takes 0.50 to 0.63 of the time of `relpscost`:

| Rows | 400 | 500 | 600 | 700 | 800 | 900 | 1,000 |
|---|---|---|---|---|---|---|---|
| `relpscost`, seconds | 3.9 | 7.1 | 10.8 | 14.7 | 22.2 | 35.1 | 59.4 |
| learned / `relpscost`, time | 0.63 | 0.58 | 0.53 | 0.50 | 0.52 | 0.54 | 0.60 |
| learned / `relpscost`, nodes | 1.42 | 1.35 | 1.32 | 1.18 | 1.12 | 1.02 | 0.99 |

- **At the training size, the gain is mostly the strong branching it skips.** The trees of the learned rule are 1.5 times larger than those of `relpscost`, and `pscost` alone already takes 0.59 of the time of `relpscost`. The learned rule is only 7% faster than `pscost` at 500 rows, but 0.66 of its time at 1,000 rows.
- **The time ratio rises again past 800 rows**, for the reason seen on maximum independent set: the strong branching of `relpscost` spreads over more nodes (97 ms per node at 400 rows, 10 ms at 1,000).
- **With SCIP's default settings**, the learned rule keeps its lead (0.74 to 0.77 of the time of `relpscost`).
- **A perfect imitation would explore 0.87 of the nodes of the learned rule**, at a size where most of the time is spent at the root.

## 5. Combinatorial auctions

**The problem.** Maximize the total price of the accepted bids, with at most one accepted bid per item. The generator of Gasse et al. (2019), 200 items and 1,000 bids for training, 300 items and 1,500 bids for the transfer (`--problem cauctions`, `experiments/ca200/`).

- The bids are the vertices of their conflict graph, which links two bids asking for a common item (mean degree about 130). The 44 features of the graph apply, and 17 features of the packing rows describe each bid through its items.
- Presolve may not aggregate bids, so that every bid keeps its own LP column. This costs `relpscost` nothing (0.98 of its time on 5 instances).
- With aggregation off, SCIP 10.1.0 returned wrong optima on 2 of 60 instances, through the dual presolving of set packing constraints. That presolving is now turned off, and the test and transfer runs below were made again after that fix ([protocol](protocol.md#exactness)).

**The learned rule makes trees of the size of those of `relpscost` in a bit more than half its time.**

| Set, 3 SCIP seeds | Rule | Nodes | Seconds | Time ratio | Node ratio |
|---|---|---|---|---|---|
| test, 200 × 1,000 | `relpscost` | 974 | 16.7 | 1 | 1 |
| | learned rule | 912 | 9.2 | 0.55 [0.52, 0.58] | 0.94 [0.84, 1.07] |
| | `pscost` | 4,244 | 20.9 | 1.25 [1.13, 1.38] | 4.05 [3.63, 4.55] |
| 300 × 1,500 | `relpscost` | 6,244 | 82.1 | 1 | 1 |
| | learned rule | 5,591 | 55.2 | 0.67 [0.61, 0.74] | 0.90 [0.81, 1.00] |

- **Its choices count here, not only its cost.** `pscost`, which skips strong branching too, is slower than `relpscost`, with trees four times larger. The learned rule takes 0.44 of its time.
- **The packing features add little** to those of the graph (0.57 against 0.59 of the time of `relpscost` on the validation instances).
- **On the larger instances**, the lead shrinks to 0.67, and features and inference take 13% of the time instead of 8%.

## 6. Against a tuned `relpscost`

Five variants of the parameters of `relpscost` were measured on the validation instances, in the study settings, with 3 SCIP seeds, against SCIP's parameters (reliable after 1 to 5 observations, lookahead 9). Time · nodes:

| Variant | Dominating set | Set cover | Auctions |
|---|---|---|---|
| reliable after 0.5 to 1 observations | 1.11 · 1.60 | 0.85 · 1.50 | 0.94 · 1.32 |
| reliable after 1 to 2 observations | 0.98 · 1.22 | 0.95 · 1.17 | 1.02 · 1.06 |
| reliable after 2 to 8 observations | 0.99 · 0.92 | 1.00 · 0.95 | 0.98 · 0.87 |
| lookahead 4 | **0.92** · 0.94 | 0.88 · 0.96 | 0.99 · 0.90 |
| reliable after 0.5 to 1 observations, lookahead 4 | 1.01 · 1.49 | **0.79** · 1.40 | **0.93** · 1.29 |

The variant chosen for each problem was then run on the test and larger instances, interleaved with `relpscost` and the learned rule. Time ratios with 95% intervals:

| Set | tuned `relpscost` / `relpscost` | learned / tuned `relpscost` | nodes, learned / tuned |
|---|---|---|---|
| Dominating set, test | 0.95 [0.90, 1.00] | 0.51 [0.44, 0.59] | 0.69 |
| Set cover, test | 0.79 [0.76, 0.82] | 0.73 [0.71, 0.75] | 0.96 |
| Set cover, 1,000 rows | 0.84 [0.80, 0.89] | 0.69 [0.65, 0.73] | 0.80 |
| Auctions, test | 0.96 [0.93, 1.00] | 0.57 [0.54, 0.60] | 0.71 |
| Auctions, 300 × 1,500 | 0.99 [0.93, 1.06] | 0.68 [0.61, 0.76] | 0.75 |

- **Tuning gains less than on maximum independent set**: 0.79 to 0.99 of the time of SCIP's parameters, against 0.68 to 0.97 there.
- **It gains most on set cover**, where strong branching costs `relpscost` the most (`pscost` alone takes 0.59 of its time). There the tuned `relpscost` makes trees about the size of those of the learned rule, and the lead of the learned rule narrows to 0.73.
- **The best parameters depend on the problem.** On the dominating set, strong branching only on candidates never branched on makes trees 1.6 times larger and the solve slower (1.11); only a shorter lookahead pays.
- In the same session, the learned rule takes 0.49 to 0.68 of the time of `relpscost` with SCIP's parameters, within 0.01 of the figures of the sections above.

Measured with `EXPERIMENT=relpscost_tuning` of `experiments/cuts/run_ablation.sh` (settings `study_rps_*` in `experiments/cuts/settings/relpscost/`, choice by `experiments/cuts/choose_relpscost.py --reference study --prefix study_rps_`). Test: 3 SCIP seeds; larger instances: seed 0.

## 7. What holds on every problem

- **The learned rule chooses about as well as `relpscost`, without paying for its strong branching.** Its trees range from smaller (dominating set) to as large (auctions, set cover at 1,000 rows), and it is faster everywhere.
- **The lead shrinks as instances grow**, when `relpscost` spreads its strong branching over more nodes.
- **Handing the top of the tree to `relpscost` is always slower.** With `relpscost` at the nodes of depth below D and the learned rule below, the trees shrink, but strong branching costs more than the nodes it saves: 1.07 to 1.57 times the time of the learned rule alone on set cover, 1.07 to 1.12 on auctions.
- **More data does not help.** The learning curves are flat from 15 to 60 training instances on set cover, as on maximum independent set.
- **Graph models, state of the tree and restarts did not help.**
  - The bipartite model of Gasse et al. imitates the expert slightly better offline on set cover, which on maximum independent set came with larger trees in SCIP. It was not carried over to C.
  - Features of the state of the tree (Zarpellon et al. 2021) change nothing offline, since strong branching chooses from the LP of the node alone.
  - SCIP's restarts make every solve 1.7 to 2.3 times slower.

Measured with the scripts of `experiments/dom_er150/`, `experiments/sc500/` (`run_model_selection.sh`, `run_test_final.sh`, `run_size_sweep.sh`, `run_headroom.sh`, `run_fallback.sh`) and `experiments/ca200/` (`run_benchmark.sh`), and with `experiments/covering/run_baselines.sh` for `pscost` and SCIP's default settings. The full write-up of every experiment, in the order they were made, is `docs/results.md` at commit `1b8d4b1`.
