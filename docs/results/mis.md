# Maximum independent set

Learned branching inside SCIP 10.1, on maximum independent set over two families of random graphs. The learned rule is a small perceptron that imitates full strong branching ([method](../method.md)). The reference is `relpscost`, SCIP's default branching rule.

- **The learned rule is faster than `relpscost` on every test set, and not only because it skips strong branching.** With cuts at the root only, it takes 0.62 of the time of `relpscost` on Erdős–Rényi graphs and 0.44 on Barabási–Albert graphs, and 0.63 and 0.52 of the time of `pscost`, which never runs strong branching.
- **It keeps its lead in a tuned configuration with cuts at the nodes**: 0.26 to 0.67 of the time of `relpscost` with the same settings, and 0.48 to 0.72 of that of `relpscost` with its parameters tuned. Together with these settings, it takes 0.14 to 0.30 of the time of SCIP as shipped; the settings alone take SCIP to 0.35 to 0.95 of its time.
- **The lead holds on larger graphs without retraining**, more so with cuts at the nodes. Graphs up to twice the training size, which take minutes to an hour per instance, keep 0.49 to 0.77 of the time of `relpscost`.
- **The two cut decisions measured leave little to learn.** Cut selection at the root and the choice of separators per instance gain at most a few percent. Every gain on the cut side came from fixed settings.
- **Imitating strong branching better would not pay in the final configuration.** A perfect imitation of the expert would remove at most 16% of the nodes. Doing better would take another training signal than the expert's choices.
- **On real graphs (DIMACS), the gain carries over wherever there is a tree to explore**: 0.59 [0.53, 0.66] of the time of `relpscost` on the 28 graphs that need more than one node and that it solves within 60 s, and never slower. On the 19 hard graphs run, it does no better than `relpscost`: 0.86 of its time on the 10 that both solve, and it fails on 2 that `relpscost` solves.
- **In the setting of Gasse et al. (2019), on their own instances**, the learned rule takes 0.46 of the time of `relpscost` at 1,000 vertices, and our version of their bipartite model 0.70. Their bipartite model, measured in SCIP 6, was 1.74 times slower than `relpscost` there.

How times and ratios are measured: [protocol](protocol.md).

## 1. Setup

**Formulation.** One binary variable per vertex, maximize their sum, one constraint $`x_u + x_v \le 1`$ per edge. The final configuration lets SCIP merge the edge constraints into clique constraints during presolve ([section 4](#4-cutting-planes-and-solver-settings)).

**Instances.** Two families, generated with explicit seeds by `mis-generator`:

| Set | Use | Mean degree |
|---|---|---|
| G(125, 0.1) | training family: 60 training, 20 validation, 20 test instances | 12.4 |
| BA(200, 8) | training family, same splits | 15.4 |
| G(150, 0.083), G(200, 0.0625), G(250, 0.05) | larger, same mean degree, 10 instances each | 12.4 |
| BA(250, 8), BA(300, 8), BA(400, 8), BA(500, 8) | larger, same k, 10 instances each (7 for BA(500, 8)) | 15.5 to 15.7 |
| G(150, p), BA(250, k) | density sweep: degree 6 to 20, k = 4 to 12, 10 instances per point | 6 to 23 |
| BA(500, 4) to BA(1500, 4) | setting of Gasse et al., 10 instances each | 8 |
| DIMACS graphs | coloring benchmark, and complements of the clique benchmark: 112 graphs of 23 to 1,035 vertices | 3 to 223 |

At the training sizes, SCIP as shipped solves an instance in about 10 s, and the final configuration in 1.5 s. The larger sets take from a minute to an hour per instance ([section 5](#5-the-final-configuration), [section 6](#larger-graphs)).

**Settings.**
- *Study settings*: presolve on, no restarts, cuts at the root only. These are the settings of Gasse et al. (2019), and they measure branching alone. The training samples were collected in them.
- *SCIP as shipped*: no parameter changed.
- *Final configuration*: SCIP's defaults, plus odd-cycle cuts at a few depths, clique lifting and no Gomory cuts (`experiments/cuts/settings/oddcycle_cliquelifting_nogomory.set`). It comes out of [section 4](#4-cutting-planes-and-solver-settings).

**Rules.**
- `relpscost`, `pscost` (pseudo-costs only, no strong branching), and `relpscost` with tuned reliability parameters ([section 5](#against-a-tuned-relpscost)).
- The expert, full strong branching (`misfullstrong`), and the same expert without its pruning (`misfullstrong_nocutoff`).
- The learned rule (`mislearned`):
  - a perceptron with two hidden layers of 32 units and 44 features of the candidate: graph, LP and search history;
  - `mlp32_h2` on Erdős–Rényi graphs, trained on the expert's samples plus two on-policy rounds;
  - `mlp32_ba1` on Barabási–Albert graphs, expert plus one round.

  The same models are used at every size and in every setting.

## 2. The learned rule against SCIP's rules

![Branching rules at the training sizes](../figures/mis_rules.png)

**The perceptron recovers most of what strong branching tells, at a fraction of its cost.** Study settings, test instances, 3 SCIP seeds (the experts: seed 0). Ratios to `relpscost`, time with 95% interval · nodes:

| Rule | G(125, 0.1) | BA(200, 8) |
|---|---|---|
| `pscost` | 1.06 [0.98, 1.16] · 1.82 | 0.93 [0.80, 1.05] · 3.39 |
| SCIP as shipped | 2.47 [2.32, 2.61] · 0.44 | 1.60 [1.46, 1.75] · 0.62 |
| expert (full strong branching) | 23.9 · 0.37 | 46.0 · 0.64 |
| **perceptron** | **0.62** [0.58, 0.65] · 0.73 | **0.44** [0.41, 0.47] · 1.02 |
| graph network over the candidates | 0.70 [0.66, 0.73] · 0.79 | 0.48 [0.45, 0.52] · 1.11 |
| bipartite model of Gasse et al. | | 0.68 [0.59, 0.77] · 1.13 |

- **The gain is more than the strong branching it saves.** The learned rule beats `pscost`, which never runs strong branching, by a wide margin: 0.63 and 0.52 of its time, with 2.5 to 3 times fewer nodes.
  - On Barabási–Albert graphs, it builds trees the size of those of `relpscost`, with nodes 40% cheaper (2.4 against 4.0 ms).
  - On Erdős–Rényi graphs, its trees are 27% smaller at the same cost per node.
- **It keeps its lead with SCIP's default settings,** which add cuts at every node: 0.62 and 0.56 of the time of `relpscost`.
- **Graph models imitate better offline, but do worse in the solver.**
  - The graph network over the candidates reaches a higher validation accuracy (0.211 against 0.194), yet explores 7 to 9% more nodes, even after an on-policy round of its own.
  - The bipartite model of Gasse et al., without constraint duals since the samples do not record them, explores 11% more nodes and costs 0.9 ms more per node.
- **Offline metrics did not predict tree size in any of these comparisons.** Neither accuracy nor score ratio did. Only the benchmark decides.

**What the model needs.**
- **The search history transfers across families.** Pseudo-costs, inferences and cutoffs carry over. The model trained on Erdős–Rényi graphs alone is as good on Barabási–Albert graphs as the one trained on them (861 against 864 nodes).
- **Mixing both families in training makes it worse** (8 to 15% more nodes).
- **More data does not help.** Half of the training instances give the same trees.

Measured with `EXPERIMENT=summary` of `experiments/cuts/run_ablation.sh` (one session, 900 runs), figure by `experiments/summary/mis_summary.py`. Models and their validation metrics are in `experiments/er125_p01/` and `experiments/ba200_k8/`.

## 3. How much better imitation could do

A learned rule cannot prune a node the way the expert does, when strong branching proves that both children are cut off. `misfullstrong_nocutoff` makes the expert's choices without that pruning, which gives the tree of a perfect imitation. Test instances, SCIP seed 0, nodes (shifted geometric means):

| Settings | Set | learned | expert | perfect imitation | perfect imitation / learned |
|---|---|---|---|---|---|
| study | G(125, 0.1) | 2,679 | 1,282 | 1,882 | 0.70 |
| | BA(200, 8) | 903 | 514 | 725 | 0.80 |
| final | G(125, 0.1) | 735 | 430 | 649 | 0.90 [0.82, 0.98] |
| | BA(200, 8) | 241 | 168 | 244 | 1.01 [0.91, 1.12] |
| | G(150, 0.054) | 401 | 231 | 343 | 0.88 [0.76, 1.05] |
| | G(150, 0.083) | 2,249 | 1,280 | 1,998 | 0.89 [0.77, 1.04] |
| | BA(250, 8) | 710 | 407 | 582 | 0.84 [0.77, 0.91] |

**With cuts at the root only, a better imitation would pay** (30% fewer nodes on Erdős–Rényi graphs). **In the final configuration, it would not**: 0 to 16% of the nodes, less in time. Retraining in those settings would need a new collection and was not done. The expert's remaining lead is its pruning, 25 to 40% of its tree.

This bounds the imitation of full strong branching, not learned branching in general. Full strong branching is not optimal, and a rule trained on the size of the tree, for instance by reinforcement learning, could make smaller trees than the expert.

**Strong branching on the model's first K candidates recovers that pruning, at a higher cost than it saves.** Ratio to the learned rule alone, time · nodes:

| Settings | K = 1 | K = 2 |
|---|---|---|
| study (ratio of shifted means) | 1.38 to 1.40 · 0.71 | 1.64 to 1.66 · 0.56 to 0.60 |
| final, 8 sets | 1.22 to 1.65 · 0.71 to 0.94 | 1.52 to 2.34 · 0.60 to 0.94 |

In the final configuration, with K = 2, the trees match the expert's (443 against 430 nodes on G(125, 0.1)). From K = 5 on, with cuts at the root only, they are smaller than the expert's and than SCIP as shipped. The learned rule alone stays the fastest everywhere.

Measured with `EXPERIMENT=headroom` and `EXPERIMENT=strong_branching` of `run_ablation.sh`, and `mis-benchmark --strong-branching K`.

## 4. Cutting planes and solver settings

**The two cut decisions measured leave little to learn. The gains came from fixed settings**, each measured against the previous configuration:

| Step | Effect on time | Effect on the trees |
|---|---|---|
| SCIP as shipped, without Gomory cuts at the nodes | 0.32 to 0.70 | same size (0.94 to 1.05) |
| odd-cycle cuts at depths 10, 40, 160, other separators at the root | 0.55 to 1.03 of the study settings, the gain growing with the size | 2 to 8 times smaller than the study settings |
| clique lifting in presolve (`constraints/setppc/cliquelifting`) | 0.78 to 0.89 | 0.64 to 0.87 |
| learned rule instead of `relpscost` | 0.43 to 0.74 | 0.79 to 1.14 |
| no Gomory cuts at the root either (learned rule) | 0.40 to 0.72 on small or sparse sets, not significant on the largest | same |

- **Gomory cuts at the nodes are pure cost.** They take 56 to 58% of the time of SCIP as shipped on the smaller Erdős–Rényi sets and leave the trees unchanged.
- **Cuts at the nodes pay more as the graphs grow.** At the training sizes they cost about what they save; on G(200, 0.0625) they halve the time.
- **Clique lifting is off by default in SCIP and speeds up every configuration,** the learned rule included, at every size.
  - It lowers the first LP bound by a quarter, but the root cut loop nearly makes up the difference.
  - The gain comes from the nodes, where clique rows stay in every LP while root cuts age out.
- **Cut selection at the root shows no headroom.** The lookahead expert of Paulus et al. (2022) scores every candidate cut by the bound it adds. It is not an upper bound, since it picks one cut at a time, but it is the target a learned selector would imitate. It closes the same share of the root gap as SCIP's selector (within 0.005 on six sets), and its trees are no smaller.
  - SCIP's root loop runs until the bound stalls, so the choice of cuts changes the path, not the end.
  - The root takes only 0.4 to 18% of the time.
- **Choosing the separators per instance would gain 1 to 7%** over the best fixed choice, and less in practice since that figure is an oracle over noisy times.
- **Not measured:** cut selection at the nodes, and a decision to separate or not at each node other than the gate of [section 8](#8-what-did-not-help).
- **Learning when to run primal heuristics has a modest bound.**
  - An oracle that starts from the optimal solution takes 0.67 to 0.83 of the time of the final configuration.
  - That leaves 3 to 33% beyond the best fixed choice per set. It is the largest lever left, and a learned policy would recover only part of it.

The settings were chosen on the test instances. On fresh instances (validation seeds 61 to 80, and 61 to 70 for the larger sets), every choice holds. The tuned learned rule takes 0.22 to 0.61 of the time of the best configuration of SCIP ([protocol](protocol.md)).

Measured with `experiments/cuts/run_ablation.sh` (experiments `clique_lifting`, `learned_oddcycle`, `tuning_learned`, `validation`, `heuristics`; settings files in `experiments/cuts/settings/`) and `mis-benchmark --cut-selector lookahead`.

## 5. The final configuration

![Configurations against SCIP as shipped](../figures/mis_configs.png)

**The learned rule in the final configuration takes 0.14 to 0.30 of the time of SCIP as shipped, and 0.18 to 0.67 of that of the best configuration of SCIP**, on nine test sets. Time ratios with 95% intervals:

| Set | / SCIP as shipped | / best SCIP configuration (`oddcycle`, lifted) | / `relpscost`, same settings | seconds, SCIP as shipped → learned |
|---|---|---|---|---|
| G(150, 0.040) | 0.20 [0.18, 0.24] | 0.21 [0.18, 0.24] | 0.29 [0.25, 0.35] | 1.1 → 0.2 |
| G(150, 0.054) | 0.16 [0.15, 0.19] | 0.38 [0.35, 0.43] | 0.47 [0.41, 0.52] | 6.7 → 1.1 |
| BA(250, 6) | 0.14 [0.10, 0.18] | 0.18 [0.15, 0.22] | 0.26 [0.20, 0.38] | 5.7 → 0.8 |
| G(125, 0.1) | 0.15 [0.14, 0.17] | 0.43 [0.39, 0.48] | 0.48 [0.45, 0.52] | 9.6 → 1.5 |
| BA(200, 8) | 0.16 [0.14, 0.18] | 0.29 [0.26, 0.33] | 0.35 [0.32, 0.38] | 9.4 → 1.5 |
| G(150, 0.083) | 0.19 [0.17, 0.22] | 0.55 [0.50, 0.59] | 0.63 [0.55, 0.71] | 28 → 5.4 |
| BA(250, 8) | 0.18 [0.16, 0.20] | 0.41 [0.34, 0.50] | 0.43 [0.37, 0.50] | 28 → 5.2 |
| G(200, 0.0625) | 0.30 [0.28, 0.32] | 0.67 [0.63, 0.73] | 0.67 [0.61, 0.73] | 307 → 93 |
| BA(300, 8) | 0.21 [0.19, 0.25] | 0.44 [0.39, 0.51] | 0.43 [0.39, 0.47] | 70 → 15 |

Against `relpscost` with the same settings, the learned branching rule accounts for a factor of 1.5 to 3.8; the separator settings and the lifting account for the rest of the gain over SCIP as shipped. Seconds are shifted geometric means. The model was trained without cuts at the nodes and was not retrained.

Measured with `EXPERIMENT=final` of `run_ablation.sh`: ten configurations interleaved on each instance, one session, 1,100 runs, all solved.

### Against a tuned `relpscost`

`relpscost` runs strong branching on a candidate until its pseudo-costs are reliable. Ten variants of its parameters, and `pscost`, were measured in the final configuration, on the validation instances, with 3 SCIP seeds. Time over that of SCIP's parameters (reliable after 1 to 5 observations, lookahead 9, strong branching iterations 0.5 of the node LP iterations):

| Variant | G(125, 0.1) | G(150, 0.083) | BA(200, 8) | BA(250, 8) |
|---|---|---|---|---|
| reliable after 0.5 to 1 observations | 0.76 | 0.85 | 0.72 | 0.77 |
| reliable after 0.5 to 1 observations, lookahead 4 | **0.70** | **0.84** | **0.66** | **0.77** |
| reliable after 0.5 to 1 observations, strong branching iterations 0.25 | 0.73 | 0.81 | 0.71 | 0.75 |
| reliable after 1 to 2 observations | 0.85 | 0.92 | 0.88 | 0.97 |
| reliable after 2 to 8 observations | 1.05 | 1.07 | 1.05 | 1.04 |
| reliable after 4 to 16 observations | 1.16 | 1.11 | 1.07 | 1.06 |
| lookahead 4 | 0.90 | 0.99 | 0.90 | 0.97 |
| lookahead 18 | 1.06 | 1.02 | 1.08 | 1.12 |
| strong branching iterations 0.25 | 0.99 | 0.97 | 1.00 | 0.99 |
| strong branching iterations 1 | 0.98 | 1.02 | 1.00 | 1.05 |
| `pscost` (no strong branching) | 0.93 | 1.25 | 0.69 | 1.01 |

**The best variant runs less strong branching, on both families**: reliable after 0.5 to 1 observations, with a lookahead of 4. Its trees are 15 to 33% larger, and its nodes cheaper. Since pseudo-cost counts are integers, it runs strong branching only on candidates never branched on; reliable after 0.25 to 0.5 observations gives the same trees. Dropping strong branching altogether goes too far: `pscost` makes trees 1.9 to 2.7 times larger, and is slower than the chosen variant on all four sets.

The chosen variant was measured once on the test instances. Time ratios with 95% intervals:

| Set | tuned `relpscost` / `relpscost` | learned / tuned `relpscost` | nodes, learned / tuned |
|---|---|---|---|
| G(125, 0.1) | 0.76 [0.71, 0.82] | 0.65 [0.62, 0.69] | 0.69 |
| G(150, 0.083) | 0.87 [0.79, 0.95] | 0.72 [0.66, 0.78] | 0.76 |
| G(200, 0.0625) | 0.97 [0.87, 1.06] | 0.70 [0.63, 0.77] | 0.69 |
| BA(200, 8) | 0.68 [0.63, 0.73] | 0.48 [0.45, 0.50] | 0.86 |
| BA(250, 8) | 0.83 [0.78, 0.89] | 0.50 [0.46, 0.56] | 0.69 |
| BA(300, 8) | 0.83 [0.72, 0.97] | 0.51 [0.43, 0.62] | 0.66 |

`relpscost` with SCIP's parameters and the learned rule were run in one session, the tuned variant the next night. A first choice, reliable after 0.5 to 1 observations without the lookahead of 4, was run interleaved with the other two in the first session: tuned over SCIP's parameters 0.73 to 1.04, learned over tuned 0.45 to 0.72, the same picture.

- **Tuning takes back part of the cost of strong branching, not the lead of the learned rule.** The learned rule takes 0.48 to 0.72 of the time of the tuned `relpscost`, against 0.32 to 0.67 of that of `relpscost` with SCIP's parameters in the same session.
- **The gain of the tuning shrinks with the size.** On G(200, 0.0625), the tuned variant is barely faster than SCIP's parameters (0.97 [0.87, 1.06]): a large tree amortizes strong branching.

Measured with `EXPERIMENT=relpscost_tuning` of `run_ablation.sh` (settings in `experiments/cuts/settings/relpscost/`, choice by `experiments/cuts/choose_relpscost.py`). Test: 3 SCIP seeds, except G(200, 0.0625) and BA(300, 8), seed 0.

## 6. Generalization

### Larger graphs

![Learned rule against relpscost along the size](../figures/mis_size.png)

**The lead shrinks with the size, much less with cuts at the nodes.** Time of the learned rule over that of `relpscost` with the same settings, 95% intervals:

| Set | Study settings | Final configuration | seconds, final: `relpscost` → learned |
|---|---|---|---|
| G(125, 0.1), training | 0.62 [0.59, 0.66] | 0.48 [0.45, 0.52] | 3.1 → 1.5 |
| G(150, 0.083) | 0.67 [0.60, 0.74] | 0.63 [0.56, 0.71] | 8.5 → 5.4 |
| G(200, 0.0625) | 0.85 [0.79, 0.90] | 0.67 [0.62, 0.73] | 138 → 93 |
| G(250, 0.05) | | 0.77 [0.72, 0.81] | 1,394 → 1,067 |
| BA(200, 8), training | 0.44 [0.40, 0.48] | 0.35 [0.32, 0.38] | 4.4 → 1.5 |
| BA(250, 8) | 0.57 [0.52, 0.62] | 0.43 [0.37, 0.49] | 11.9 → 5.2 |
| BA(300, 8) | 0.74 [0.62, 0.89] | 0.43 [0.39, 0.47] | 35 → 15 |
| BA(400, 8) | | 0.49 [0.40, 0.62] | 362 → 179 |

On BA(500, 8), 7 instances were run. Neither rule solves 4 of them in 3,600 s. On the other 3, the learned rule takes 0.22, 0.47 and 0.81 of the time of `relpscost` (434 s against 1,944 s on the first).

- **The cost per node explains the erosion.** A learned decision costs the same at every size: 0.9 ms per node on Erdős–Rényi graphs, 2.3 to 2.4 ms on Barabási–Albert graphs, with cuts at the root only. `relpscost` pays for strong branching only until its pseudo-costs are reliable, and a large tree amortizes it: 0.95 → 0.74 ms and 4.0 → 2.4 ms from the training size to the largest set.
- **Beyond the training size, the trees of the learned rule are smaller than those of `relpscost`** (0.71 to 0.89 of its nodes). On G(250, 0.05), a node costs about as much with both rules, and the whole gain comes from the smaller tree.
- **Cuts at the nodes add rows to every strong branching LP of `relpscost`,** while a learned decision costs the same. That is the likely reason the lead holds better in the final configuration.
- **The graph models do not generalize better.**
  - The graph network over the candidates is never faster than the perceptron.
  - The bipartite model scores a graph that grows with the instance: it is 1.6 times slower than `relpscost` at BA(300, 8).

![Learned rule against relpscost along the density](../figures/mis_density.png)

**Along the density** (both rules with odd-cycle cuts and clique lifting), the learned rule takes 0.53 to 0.67 of the time of `relpscost` on G(150, p) and 0.35 to 0.53 on BA(250, k). At k = 4, SCIP solves every instance at the root and there is nothing to learn.
- **On dense graphs,** its trees are smaller (by up to a third), and half of the gain comes from the node LPs.
- **On sparse graphs,** the gain is the strong branching it replaces.

### Setting of Gasse et al. (2019)

Gasse et al. test on Barabási–Albert graphs of affinity 4. They train on 500 vertices and test on 500, 1,000 and 1,500, in SCIP 6.0.1 with the study settings. On this problem, none of their learned rules beats `relpscost` beyond the training size. Their bipartite model is 1.74 times slower at 1,000 vertices.

- **On their instances, the perceptron trained on BA(200, 8) takes 0.46 [0.39, 0.53] of the time of `relpscost` at 1,000 vertices.**
  - The instances are made by their own generator (`experiments/gasse/generate_instances.py`), BA(1000, 4), 10 instances, their settings.
  - The learned rule explores 0.60 of the nodes of `relpscost`.
- **Their clique formulation makes no difference.** Against the edge formulation of the same graphs: 1.06 [0.86, 1.25] of the time, 1.08 of the nodes. On graphs this sparse, the greedy clique partition finds few cliques beyond the edges.
- **In one setup, on their instances, our version of their bipartite model beats `relpscost`, and the perceptron is faster still.**
  - The bipartite model, trained on BA(200, 8) without constraint duals, takes 0.70 [0.58, 0.83] of the time of `relpscost`, with 0.90 of its nodes.
  - The perceptron is 1.51 [1.24, 1.84] times faster than the bipartite model, with 1.5 times fewer nodes.
  - Their 1.74 was measured in SCIP 6.0.1, on other machines and with their own training, so the gap between 0.70 and 1.74 cannot be split between the solver, the machine and the model.
  - On our denser graphs, the same bipartite model is slower than `relpscost` from BA(250, 8) on (1.6 times at BA(300, 8)), while the perceptron stays faster.
- **Their node counts are not comparable with ours.** They average only the instances that every rule solved, which leaves out the hardest ones: full strong branching solved 74 of their 100 runs at 1,000 vertices.
- **On our generator's graphs of the same size**, the learned rule takes:
  - 0.35 [0.28, 0.43] of the time of `relpscost` in the study settings, at 1,000 vertices;
  - 0.29 [0.25, 0.35] in the final configuration, at 1,000 vertices;
  - 0.28 [0.24, 0.32] in the final configuration, at 1,500 vertices.

  At 500 vertices, the final configuration solves the instances in 3 nodes, so there is nothing to learn.
- **A perfect imitation would remove about 17% of the nodes at 1,000 vertices** (3 instances). The trees are only about a hundred nodes, and a collection at that size would cost 40 minutes of expert time per instance.

Measured with `experiments/gasse/run_formulations.sh` and `EXPERIMENT=gasse`, `gasse_bipartite`, `gasse_headroom` and `larger` of `run_ablation.sh`; results in `experiments/cuts/results/`.

### Real graphs

**On the graphs of the DIMACS benchmarks, the model trained on G(125, 0.1) keeps its lead wherever there is a tree to explore. On the hardest graphs, it does no better than `relpscost`.**

- **The instances.**
  - 112 graphs of 23 to 1,035 vertices, with mean degrees from 3 to 223 (`experiments/dimacs/prepare_instances.py`).
  - 67 are graphs of the coloring benchmark, taken as they are.
  - 45 come from the clique benchmark, taken as their complements, since a maximum clique is an independent set of the complement.
  - Graphs with more than 30,000 edges are left out.
- **The runs.**
  - `mlp32_h2` and `relpscost` in the final configuration, 3,600 s.
  - A first run of `relpscost` with a limit of 60 s split the graphs: the 85 it solved were run with 3 SCIP seeds. The 27 others were run with seed 0, from the smallest gap left at 60 s to the largest.
  - The first 19 were run. The 8 left (the complements of brock400_1 to brock400_4 and sanr400_0.7, and flat300_20, flat300_26 and flat300_28) kept a gap of 190 to 230% at 60 s. Neither rule solves DSJC500.1 or the complement of C500.9 in 3,600 s, which kept 146 and 166%.
  - Every solved run agrees on the optimum, and the optima of the clique benchmark are the published clique numbers.

| Graphs solved by `relpscost` within 60 s | Instances | Time / `relpscost` | Nodes | Seconds, `relpscost` → learned |
|---|---|---|---|---|
| solved at the root | 57 | 0.98 [0.94, 1.01] | 1.01 | 0.3 → 0.3 |
| 2 to 100 nodes | 17 | 0.59 [0.52, 0.66] | 1.19 | 2.5 → 1.6 |
| more than 100 nodes | 11 | 0.59 [0.50, 0.72] | 1.35 | 14.2 → 8.9 |

- **The learned rule is slower on none of the 85 graphs.** Its worst ratio is 1.01.
  - On the complement of C125.9, which has the density of the training graphs, it takes 0.43 of the time.
  - On the complement of gen400_p0.9_75 it takes 0.42, and on le450_25c 0.44.
  - On the complements of brock200_2 and brock200_3 it is even (0.98 and 1.01), with trees 2 to 2.5 times larger.
- **On the hard graphs, it does no better than `relpscost`.** Of the 19 run, both rules solve 10, `relpscost` alone 2, and neither 7.
  - On the 10 that both solve, it takes 0.86 of the time of `relpscost`, with as many nodes (1.04). The ratios range from 0.24 to 1.45.
  - Every graph that both solve, and every graph that only one solves:

| Graph | `relpscost`, seconds | Learned rule, seconds | Time ratio | Node ratio |
|---|---|---|---|---|
| san400_0.7_3, complement | 423 | 103 | 0.24 | 0.11 |
| san400_0.7_2, complement | 73 | 46 | 0.64 | 0.90 |
| sanr200_0.9, complement | 255 | 167 | 0.66 | 0.67 |
| DSJC250.9 | 163 | 146 | 0.90 | 2.57 |
| DSJC250.5 | 149 | 153 | 1.03 | 1.44 |
| le450_15c | 2,204 | 2,297 | 1.04 | 1.35 |
| sanr200_0.7, complement | 182 | 191 | 1.05 | 1.01 |
| brock200_4, complement | 98 | 112 | 1.15 | 1.24 |
| brock200_1, complement | 292 | 369 | 1.26 | 1.20 |
| gen400_p0.9_65, complement | 457 | 663 | 1.45 | 2.94 |
| gen400_p0.9_55, complement | 2,858 | not solved: best solution 50, optimum 55 | | |
| p_hat300-3, complement | 1,172 | not solved: optimum found, bound 42.7 | | |

- **The two failures are of different kinds.**
  - On gen400_p0.9_55, the primal side fails. The learned rule proves the bound of 55 but never finds the hidden clique of 55 vertices, which `relpscost` finds.
  - On p_hat300-3, the proof fails. The learned rule finds the optimum, 36, but its tree is still open after an hour (290,196 nodes, bound 42.7). `relpscost` closes its tree in 122,705 nodes.
  - Both failures repeat with SCIP seeds 1 and 2. On p_hat300-3, the learned rule stops at a bound of 42.1 and 42.3, and `relpscost` closes its tree on all three seeds, in 760 to 1,172 s. On gen400_p0.9_55, the learned rule ends at 50 or 51 on every seed. `relpscost` varies widely there: 2,858 s with seed 0, 165 s with seed 1, and not solved with seed 2 (best solution 51).
- **On the 7 graphs that neither rule solves, the two rules end close.**
  - These graphs are C250.9, C500.9, DSJC250.1, DSJC500.1, le450_5a, le450_5b and le450_15d.
  - The dual bounds at 3,600 s differ by at most 1.1.
  - The learned rule ends with the better solution on DSJC250.1 (44 against 43) and DSJC500.1 (52 against 49), and the worse one on C500.9 (50 against 52).

Measured with `EXPERIMENT=dimacs` of `run_ablation.sh` (sets `dimacs_easy` and `dimacs_hard`, split by `experiments/dimacs/split_instances.py`); results in `experiments/cuts/results/dimacs/`.

## 7. Where the time goes

![Share of the solving time spent in the learned rule](../figures/mis_ml_cost.png)

**The part that dominates the solving time changes with the configuration and the instances.**
- In SCIP as shipped, Gomory cuts at the nodes dominate on small Erdős–Rényi graphs (56 to 58%).
- In the best configuration of SCIP, strong branching dominates on small or sparse graphs (41 to 62%).
- Everywhere, the node LPs take over as graphs grow larger or denser (up to 69%).

**Features and inference take 2.7 to 4.9% of the time of the learned rule** in the final configuration, about two thirds of it in the features.

**Where the learned rule saves time.** Change of the mean solving time, in seconds, when the learned rule replaces `relpscost` (both with odd-cycle cuts and clique lifting, before the faster features below):

| Set | Total | Branching rule | Features and inference | Node LPs | Heuristics | Other |
|---|---|---|---|---|---|---|
| G(125, 0.1) | −1.23 (0.65) | −1.49 | +0.18 | −0.09 | +0.26 | −0.09 |
| BA(200, 8) | −2.96 (0.45) | −3.25 | +0.16 | −0.06 | +0.28 | −0.09 |
| G(150, 0.083) | −3.65 (0.64) | −2.27 | +0.60 | −1.15 | −0.08 | −0.75 |
| BA(250, 8) | −6.74 (0.50) | −5.78 | +0.48 | −1.22 | +0.47 | −0.70 |
| G(200, 0.0625) | −49.6 (0.72) | −13.9 | +15.3 | −39.1 | −5.09 | −6.88 |
| BA(300, 8) | −19.8 (0.50) | −12.9 | +1.49 | −6.37 | +0.46 | −2.54 |

- **At the training sizes and on every Barabási–Albert set,** the gain is the strong branching the model replaces, for a tenth of its cost.
- **On G(200, 0.0625),** the model cost more than the strong branching it replaced. The whole gain came from a tree 29% smaller and 39 s less of node LPs.

**Cheaper features.** A profile put half of the cost of the features in adjacency tests. Three changes leave every feature and every score identical to the bit:
- an adjacency bit matrix;
- triangles counted over pairs of fractional neighbours;
- dense layers computing four outputs at a time.

Features became 2.3 to 3.4 times cheaper, inference 2.3 times cheaper, and the solving time fell by 2 to 11%.

Measured with `mis-benchmark --statistics-dir` (SCIP's statistics as JSON) and `experiments/profile/time_breakdown.py`, experiments `time_profile` and `density_profile` of `run_ablation.sh`.

## 8. What did not help

| Idea | Result |
|---|---|
| On-policy samples (DAgger) with graph and LP features only | about 4% fewer nodes, within the noise |
| On-policy samples with the search history | one round removes 12% of the nodes, a second round nothing |
| 12 more graph and LP features (version 2) | within the noise (−4.5% on the test, +4% on the transfer set) |
| Training to maximize the strong branching score of the choice | higher offline score ratio (0.69 against 0.64), larger trees (3,096 against 2,711 nodes) |
| Training on both graph families | 8 to 15% more nodes than one family |
| More training instances | half of them give the same trees |
| Graph network over the candidates, with its own on-policy round | 7 to 9% more nodes than the perceptron |
| Bipartite model of Gasse et al. | 11% more nodes, 46% more time |
| Lookback: label smoothing and parent-as-target term (Gupta et al. 2022) | within the noise of the training seed |
| Strong branching on the model's first K candidates | smaller trees, 1.2 to 2.3 times slower |
| Learned cut selection at the root (bounded by the lookahead expert) | same root gap within 0.005 |
| Separators chosen per instance (oracle over five configurations) | 1 to 7% |
| Separation gate: odd-cycle cuts only at nodes close to the cutoff | half the tree reduction lost, no faster than without node cuts |
| No distribution diving | 4 to 9% on small sets, nothing beyond |
| Retraining in the final configuration | not done: a perfect imitation would gain 0 to 16% of the nodes |

The full write-up of every experiment, in the order they were made, is `docs/results.md` at commit `1b8d4b1`.
