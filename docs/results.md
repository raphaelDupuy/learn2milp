# Results

Learned branching rules (see [learning-to-branch.md](learning-to-branch.md)) compared with SCIP's default rule, `relpscost` (how the rules work: [Branching in SCIP](learning-to-branch.md#branching-in-scip)). Unless a section says otherwise, node counts and times are shifted geometric means over the instances and SCIP seeds, as computed by `mis-benchmark` (shift 100 for nodes, 1 s for times), and a ratio between two rules is the geometric mean of the per-instance ratios; models and result tables are in `experiments/`. Later sections turn to the cutting planes, the solver settings, the primal heuristics and the setting of Gasse et al., then to other problems: a pilot on the job shop, a pilot on minimum dominating set and set cover, the learned rule on the dominating set and on set cover, and combinatorial auctions.

## Summary of maximum independent set

The branching rules at the training sizes and the density sweep were solved again in one session, so that every time in a figure is compared with `relpscost` measured in the same session: `EXPERIMENT=summary` of `experiments/cuts/run_ablation.sh` (configurations `study`, `default`, `pscost`, `learned_study`, `gnn_study`, `gcnn_study` on the test instances of G(125, 0.1) and BA(200, 8) with SCIP seeds 0 to 2, then `oddcycle_cliquelifting` and `learned_oddcycle_cliquelifting` on the twelve sets of the density sweep with seed 0; 900 runs, all solved, tables in `experiments/cuts/results/summary/`). The runs made again explored the same trees as in the earlier sessions. The other figures come from the [final run](#final-run). `experiments/summary/mis_summary.py` draws them (`uv run --group figures`, which adds matplotlib) and writes the numbers behind each to `experiments/summary/results/`. Ratios are geometric means of the per-instance ratios (times unshifted, nodes shifted by 100), with 95% bootstrap intervals over the instances.

![Branching rules at the training sizes](figures/mis_rules.png)

**Branching rules, study settings, test instances** (3 SCIP seeds, the experts on seed 0). The perceptron takes 0.62 of the time of `relpscost` on Erdős–Rényi graphs and 0.44 on Barabási–Albert graphs, with 0.73 and 1.02 of its nodes. The graph model explores 7 to 9% more nodes than the perceptron and takes 0.70 and 0.48 of the time of `relpscost`; the bipartite model of Gasse et al. takes 0.68. The expert explores 0.37 and 0.64 of the nodes in 24 and 46 times the time. The experts were not solved again: their runs come from an earlier session, so their times may be off by a few percent; their nodes are exact.

![Learned rule against relpscost along the size](figures/mis_size.png)

**Along the size** ([final run](#final-run), one session). The lead of the learned rule shrinks with the size in the study settings (time ratio 0.62 → 0.85 on Erdős–Rényi graphs, 0.44 → 0.75 on Barabási–Albert graphs), much less in the deployed settings (`oddcycle`, lifted, without Gomory cuts: 0.48 → 0.67 and 0.35 → 0.43). Beyond the training sizes, its trees have 0.71 to 0.89 of the nodes of `relpscost` in both settings, though three of the eight intervals reach 1.

![Configurations against SCIP as shipped](figures/mis_configs.png)

**Configurations against SCIP as shipped** (final run). The learned rule in the deployed settings takes 0.15 to 0.30 of the time of SCIP with its default settings, against 0.35 to 0.54 for the best configuration of SCIP (`relpscost` with `oddcycle`, lifted). In the study settings, the learned rule falls back towards SCIP as shipped at the largest sizes; with the cuts at the nodes it does not.

![Learned rule against relpscost along the density](figures/mis_density.png)

**Along the density** (the sets of [Where the time goes](#where-the-time-goes), 10 instances per point, both rules with `oddcycle`, lifted). The learned rule takes 0.53 to 0.67 of the time of `relpscost` on G(150, p) and 0.35 to 0.53 on BA(250, k), except at k = 4, where SCIP solves every instance at the root. Its trees are smaller than those of `relpscost` from a mean degree of 12 on, by up to a third on the densest graphs; on the sparsest Erdős–Rényi graphs they are larger, yet faster.

![Share of the solving time spent in the learned rule](figures/mis_ml_cost.png)

**Cost of the learned rule** (final run, deployed settings). Features and inference take 2.7 to 4.9% of the solving time, about two thirds of it in the features, slightly more on the larger graphs.

## Erdős–Rényi G(125, 0.1)

20 test instances and 20 transfer instances G(150, 0.05), 3 seeds, node counts (`experiments/er125_p01/`):

| Model | Features | Training samples | Test nodes | Transfer nodes |
|---|---|---|---|---|
| `relpscost` (SCIP default) | | | 3,584 | 732 |
| `mlp32` | 18 | expert | 2,711 | 733 |
| `mlp32_dagger1` | 18 | expert + on-policy | 2,606 | 699 |
| `mlp32_onpolicy1` | 18 | on-policy | 2,582 | 713 |
| `mlp32_v2` | 30 | expert + on-policy | 2,485 | 732 |
| `mlp32_h0` | 44 | expert | 2,940 | |
| `mlp32_h1` | 44 | expert + one on-policy round | 2,583 | 748 |
| `mlp32_h2` | 44 | expert + two on-policy rounds | 2,598 | 718 |

On-policy samples bring about 4% fewer nodes, on about 42 of the 60 runs of each set. The gain is small (within the instance-to-instance noise), and the offline validation metrics do not improve: with these features and this model size, the nodes visited during training are not what limits the learned rule. The training seed, measured later on the history models, moves the node counts by about 2%.

The 12 features of version 2 do not settle the matter either: `mlp32_v2` explores 4.5% fewer nodes than `mlp32_dagger1` on the test set but 4% more on the transfer set, both within the noise. A network twice as wide reaches the same validation accuracy (0.137), so the inputs, not the size of the model, are the limit. Two side results are worth keeping in mind. Training the model to maximize the strong branching score of its choice, instead of imitating the expert's choice, raised the offline score ratio (0.64 to 0.69) but gave larger trees (3,096 nodes on the test set): the score ratio must not be used to select a model. And the strong branching score of a vertex at the parent node, used alone to choose, reaches a score ratio of 0.65 on the expert's nodes and 0.83 on the on-policy ones, above every model here: what the search has already learned about a variable says more than the local structure of the graph.

The search history of version 3 (pseudo-costs, inferences, cutoffs, distance to the incumbent) raises the validation accuracy from 0.14 to 0.19 but not the performance in the solver: `mlp32_h1` and `mlp32_h2` are within the noise of `mlp32_v2`. With these features the on-policy samples do matter, since the pseudo-costs seen at a node depend on the rule that drove the search: the model trained on the expert's samples alone is the worst of all, and one on-policy round removes 12% of its nodes. A second round brings nothing more. The `mlp32_v2` samples were collected in the previous sample format and are not reproducible with the current collector; the three `mlp32_h*` models are.

Across all these models, neither the score ratio nor the accuracy measured on the validation samples predicted the size of the search trees: only the benchmark does.

## Generalization to Barabási–Albert graphs

Another graph family tells the two kinds of features apart. On 20 Barabási–Albert graphs with 200 vertices and $`k = 8`$ (`data/instances/ba200_k8/test`, seeds 81 to 100, never seen during training; 3 seeds, all solved), relpscost explores 846 nodes in 6.1 s, `mlp32_v2` 1,033 nodes in 3.1 s and `mlp32_h2` 861 nodes in 2.8 s. Both learned rules stay about twice as fast as relpscost on every instance, and the model with the search history explores 15% fewer nodes than the one without (on 17 of the 20 instances), as many as relpscost: the history generalizes across families where the static features do not. Results are in `experiments/ba200_k8/results/`; the instances are generated with

```bash
./build/mis-generator batch --family barabasi_albert --n-values 200 --k-values 8 \
    --seeds $(seq -s, 81 100) --output-dir data/instances/ba200_k8/test
```

## Training on Barabási–Albert graphs

Training on this family does not do better. `experiments/ba200_k8/build_dataset.sh` builds a dataset with the same splits as `er125_p01` (training seeds 1 to 60, validation 61 to 80, test 81 to 100): the expert's samples took about 1.5 hours with 7 parallel jobs (383 s per training instance on average, 19 minutes at most), and one on-policy round (`ba200_k8_mix1`, driven by a first two-family model) as long again. Three models are compared, each trained twice with different training seeds (results of the first in `experiments/*/results/`):

| Model | Training samples | Barabási–Albert test | Erdős–Rényi test | Transfer (first seed) |
|---|---|---|---|---|
| `relpscost` | | 846 | 3,584 | 732 |
| `mlp32_h2` | Erdős–Rényi: expert + two rounds | 861 / 877 | 2,598 / 2,660 | 718 |
| `mlp32_ba1` | Barabási–Albert: expert + one round | 864 / 854 | 2,788 / 2,750 | 746 |
| `mlp32_mix1` | both | 936 / 1,000 | 2,712 / 2,684 | 742 |

The training seed moves the node counts by about 2%. The model trained on Erdős–Rényi graphs alone is as good on Barabási–Albert graphs as the one trained on them, and the model trained on both families is the worst on Barabási–Albert graphs (8% and 15% more nodes than `mlp32_h2`), although each family alone does well; why mixing hurts has not been established. More data of the family would not help either: `mlp32_ba1` trained on half of its instances (seeds 1 to 30) explores 848 and 862 nodes. No learned rule explores fewer nodes than relpscost on this family, while all of them solve about twice as fast.

## Graph neural network

A graph neural network over the candidates of the node (`--hidden 32 --graph-layers 2`, see [learning-to-branch.md](learning-to-branch.md#graph-models)) imitates the expert better than the multilayer perceptron trained on the same samples, on every validation set and at every epoch, and yet explores more nodes in SCIP. Validation metrics of the exported model; node counts on the test sets as above, two values for two training seeds:

| Model | Training samples | Validation accuracy | Validation score ratio | Barabási–Albert test | Erdős–Rényi test | Transfer |
|---|---|---|---|---|---|---|
| `mlp32_ba1` | Barabási–Albert: expert + mix1 | 0.194 | 0.645 | 864 / 854 | 2,788 / 2,750 | 746 |
| `gnn32x2_ba1` | Barabási–Albert: expert + mix1 | 0.211 | 0.662 | 946 / 981 | 2,920 | |
| `mlp32_gnn1` | Barabási–Albert: expert + mix1 + gnn1 | 0.204 | 0.659 | 874 | | |
| `gnn32x2_gnn1` | Barabási–Albert: expert + mix1 + gnn1 | 0.222 | 0.680 | 959 | | |
| `mlp32_h2` | Erdős–Rényi: expert + h1 + h2 | 0.185 | 0.671 | 861 / 877 | 2,598 / 2,660 | 718 |
| `gnn32x2_h2` | Erdős–Rényi: expert + h1 + h2 | 0.214 | 0.687 | 915 | 2,795 | 763 |

(The two `gnn1` models are validated on a set that also contains the `gnn1` samples.) On Barabási–Albert graphs, `gnn32x2_ba1` explores 8.5% more nodes than `mlp32_ba1` (95% interval [1.04, 1.13] on the ratio), on 15 of the 20 instances; on Erdős–Rényi graphs, `gnn32x2_h2` explores 7% more than `mlp32_h2` ([1.01, 1.15]).

A graph model leads the search to other nodes than the samples it was trained on, which a perceptron's on-policy round does not cover. An on-policy round driven by the graph model itself (`ba200_k8_gnn1`, collected with `scripts/collect_on_policy.sh` and `gnn32x2_ba1`: 41,150 samples, the model agreeing with the expert at 29% of the nodes) does not close the gap: trained on the same samples, the graph model explores 959 nodes and the perceptron 874 (ratio 1.087, [1.02, 1.17]). The cost of the graph model inside SCIP is small: on an idle machine, `gnn32x2_ba1` solves in 2.97 s per instance against 2.86 s for `mlp32_ba1`, and `gnn32x2_h2` in 2.83 s against 2.63 s; the solving times follow the node counts. (The other graph-model runs were timed while other computations ran: only their node counts are reported.)

This network sees only the candidates and the edges between them. The reference graph model for imitating strong branching (Gasse et al., 2019) works on the bipartite graph of all the variables and the constraints, with features on both sides; the next section tries it.

## Bipartite graph model

The bipartite model (`--hidden 32 --bipartite-rounds 1`, see [learning-to-branch.md](learning-to-branch.md#graph-models)) follows Gasse et al. (2019) on the free vertices and the edge constraints between them, without the constraint duals that the samples do not record. Trained on the same Barabási–Albert samples as `mlp32_ba1` (expert + mix1, 20 epochs, 9 minutes on a GTX 1050 Ti), it sits between the perceptron and the candidate graph model offline and explores the most nodes of the three in SCIP, while each node costs about 0.9 ms more to score:

| Model | Validation accuracy | Validation score ratio | Barabási–Albert test nodes | Time per instance |
|---|---|---|---|---|
| `mlp32_ba1` | 0.194 | 0.645 | 864 | 2.86 s |
| `gnn32x2_ba1` | 0.211 | 0.662 | 946 | 2.97 s |
| `gcnn32x1_ba1` | 0.205 | 0.653 | 966 | 4.17 s |

(times on an idle machine; ratio of `gcnn32x1_ba1` to `mlp32_ba1` 1.106, 95% interval [1.04, 1.19], more nodes on 17 of the 20 instances.)

## How far imitation can go

The expert prunes a node as soon as strong branching proves that its bound reaches the cutoff. A learned rule cannot: it does not solve the children's LPs, so SCIP creates, solves and prunes those children, each of them a node. The rule `misfullstrong_nocutoff` makes the expert's choices without this pruning, which gives the tree a perfect imitation of the expert would explore (SCIP seed 0, 20 test instances, all solved; results in `experiments/*/results/test_expert*.csv`):

| SCIP seed 0, test nodes | Erdős–Rényi | Barabási–Albert |
|---|---|---|
| expert, `misfullstrong` | 1,282 | 514 |
| expert without pruning, `misfullstrong_nocutoff` | 1,882 | 725 |
| `mlp32_h2` (Erdős–Rényi) | 2,679 | 815 |
| `mlp32_ba1` (Barabási–Albert) | | 903 |
| `relpscost` | 3,596 | 863 |

The pruning accounts for about 30% of the expert's tree (47% more nodes without it on Erdős–Rényi, 41% on Barabási–Albert): the target of imitation is 1,882 nodes, not 1,282. The best perceptron is still 42% above it on Erdős–Rényi and 12% on Barabási–Albert, so a better imitation would pay; but the models agree with the expert at about one node in five, and the graph models, closer to the expert offline, are not closer to it in the solver.

## Lookback

The lookback options (`--smoothing`, `--lookback-weight`, see [learning-to-branch.md](learning-to-branch.md#lookback)) were tried on the perceptron, with the recipes of `mlp32_h2` and `mlp32_ba1`: smoothing $`\varepsilon = 0.1`$ alone (`_z`), smoothing and the Parent-as-Target term with $`\lambda = 0.2`$, the choice of Gupta et al. (2022) for independent sets (`_zpat`), and the term alone (`_ypat`). Test nodes, training seed 0 (reference: two seeds):

| Variant | Erdős–Rényi test | Barabási–Albert test |
|---|---|---|
| reference | 2,598 / 2,660 | 864 / 854 |
| `_z` | 2,612 | 911 |
| `_zpat` | 2,558 | 839 |
| `_ypat` | 2,653 | 855 |

All the differences are within the noise of the training seed, and the validation accuracy does not move (0.18 to 0.19). The Parent-as-Target term does not change the behaviour it targets: at the nodes where the lookback condition holds, the models pick one of the parent's second-best candidates 24 to 25% of the time, with or without it. Its target is the model's own distribution at the parent, which says little when the model finds the parent's best candidate at one node in five; and which candidate strong branching ranked second at the parent is not known to a rule that does not run strong branching.

## Strong branching on the model's first candidates

Strong branching does what no imitation can: it proves that a node can be pruned before creating its children. With `--strong-branching K` (see [learning-to-branch.md](learning-to-branch.md#3-evaluation-inside-scip)), the learned rule runs it on the K candidates its model ranks first. Shifted geometric means over the 60 test runs, times on an idle machine, `mlp32_h2` on Erdős–Rényi graphs and `mlp32_ba1` on Barabási–Albert graphs:

| Rule | Erdős–Rényi nodes | time | Barabási–Albert nodes | time |
|---|---|---|---|---|
| SCIP with default settings | 1,537 | 11.2 s | 487 | 9.06 s |
| `relpscost` | 3,584 | 3.85 s | 846 | 5.94 s |
| learned rule | 2,598 | 2.63 s | 864 | 2.86 s |
| learned rule, K = 1 | 1,851 | 3.69 s | 612 | 3.96 s |
| learned rule, K = 2 | 1,460 | 4.32 s | 519 | 4.74 s |
| learned rule, K = 3 | 1,350 | 4.91 s | 512 | 5.55 s |
| learned rule, K = 5 | 1,224 | 6.44 s | 454 | 7.10 s |
| learned rule, K = 10 | 1,222 | 11.0 s | 471 | 12.3 s |

(All rules but the first use the study settings: presolving on, no restarts, cuts at the root only. Full strong branching explores 1,282 and 514 nodes with SCIP seed 0.)

From K = 5 on, the trees are smaller than those of SCIP with its default settings and its cuts at every node, and smaller than full strong branching's: the model's ranking and the pruning together do better than strong branching on every candidate. Each evaluated candidate costs two LP solves, so the solving time grows with K and the learned rule without strong branching stays the fastest: 32% faster than `relpscost` on Erdős–Rényi graphs and twice as fast on Barabási–Albert graphs. With K = 1, the rule beats `relpscost` on both counts on Barabási–Albert graphs (28% less time, 95% interval [0.66, 0.77] on the ratio, and 28% fewer nodes) and matches its time with half the nodes on Erdős–Rényi graphs ([0.92, 1.02]).

Against SCIP with its default settings, every rule run with the study settings is faster, which comes from the settings rather than from learning (`relpscost` alone is three times faster); with K = 5, the learned rule also explores fewer nodes, on both families.

## Larger instances

`experiments/generalization/run_benchmark.sh` evaluates the models trained on G(125, 0.1) and BA(200, 8), without retraining, on larger graphs of the same families (same mean degree for Erdős–Rényi graphs, same $`k`$ for Barabási–Albert graphs), 10 instances per size, SCIP seed 0, one run at a time on an idle machine (12 h in all, every run solved; `scripts/watch_progress.sh` follows its progress log). The learned rule uses the perceptron (`mlp32_h2`, `mlp32_ba1`), alone or with strong branching on its K first candidates, the candidate graph model (`gnn32x2_h2`, `gnn32x2_ba1`) or the bipartite model (`gcnn32x1_ba1`, Barabási–Albert only). Shifted geometric means of nodes and seconds; tables in `experiments/generalization/results/`:

| Instances | SCIP, default settings | `relpscost` | MLP | MLP, K = 1 | MLP, K = 2 | GNN | GCNN |
|---|---|---|---|---|---|---|---|
| G(150, 0.083) | 4,825 · 29.3 s | 15,116 · 13.6 s | 10,642 · 10.2 s | 7,083 · 14.4 s | 5,388 · 17.0 s | 10,199 · 10.5 s | |
| G(200, 0.0625) | 93,064 · 316.5 s | 388,752 · 322.6 s | 320,583 · 311.5 s | 239,866 · 500.4 s | 169,015 · 566.2 s | 297,819 · 326.9 s | |
| BA(250, 8) | 2,301 · 29.4 s | 5,498 · 18.4 s | 4,149 · 11.5 s | 2,892 · 16.9 s | 2,474 · 22.2 s | 4,939 · 13.3 s | 5,545 · 22.1 s |
| BA(300, 8) | 6,172 · 71.3 s | 22,174 · 65.1 s | 19,821 · 54.3 s | 14,208 · 86.3 s | 11,618 · 111.8 s | 19,575 · 57.2 s | 24,428 · 104.2 s |

Ratio to `relpscost`, from the training size (20 test instances, 3 seeds) up: geometric mean over the instances of the per-instance ratio (time unshifted, nodes shifted by 100), with a paired bootstrap 95% interval:

| Family | size | MLP time | MLP nodes | GNN time | GNN nodes | GCNN time | GCNN nodes |
|---|---|---|---|---|---|---|---|
| Erdős–Rényi | 125 (training) | 0.68 [0.64, 0.72] | 0.73 [0.67, 0.80] | 0.73 [0.69, 0.77] | 0.79 [0.72, 0.86] | | |
| | 150 | 0.75 [0.67, 0.83] | 0.71 [0.61, 0.81] | 0.77 [0.69, 0.86] | 0.68 [0.57, 0.77] | | |
| | 200 | 0.97 [0.90, 1.03] | 0.83 [0.77, 0.88] | 1.01 [0.88, 1.17] | 0.77 [0.65, 0.89] | | |
| Barabási–Albert | 200 (training) | 0.47 [0.44, 0.51] | 1.02 [0.89, 1.18] | 0.49 [0.45, 0.53] | 1.11 [0.97, 1.28] | 0.68 [0.59, 0.78] | 1.13 [0.99, 1.30] |
| | 250 | 0.62 [0.57, 0.69] | 0.76 [0.68, 0.85] | 0.72 [0.63, 0.85] | 0.90 [0.80, 1.04] | 1.20 [1.05, 1.38] | 1.01 [0.93, 1.09] |
| | 300 | 0.83 [0.69, 1.00] | 0.89 [0.74, 1.08] | 0.88 [0.80, 0.97] | 0.88 [0.81, 0.96] | 1.60 [1.46, 1.76] | 1.10 [1.03, 1.18] |

The models carry over to larger graphs in node counts: the perceptron and the candidate graph model explore fewer nodes than `relpscost` on every larger set, and strong branching on the perceptron's first candidates divides them again by 1.3 to 2. The gain in time shrinks with the size and vanishes on G(200, 0.0625).

Time per node (total time over total nodes) explains it. A learned decision costs about the same at every node: 0.92, 0.92 and 0.89 ms for the perceptron on Erdős–Rényi graphs of 125, 150 and 200 vertices, 2.44, 2.31 and 2.33 ms on Barabási–Albert graphs of 200, 250 and 300 vertices. `relpscost` pays for strong branching only until its pseudo-costs are reliable, which a large tree amortizes: 0.95, 0.84 and 0.74 ms, and 4.02, 2.83 and 2.40 ms. Strong branching on the model's candidates, which pays at every node, is 1.3 to 1.8 times slower than `relpscost` on the largest sets. SCIP with its default settings, whose cuts at every node shrink the trees two to four times, catches up with the study settings in time on the largest sets.

The graph models do not generalize better than the perceptron. The candidate graph model, which explores 7 to 9% more nodes than the perceptron at the training size, explores as many on the largest sets (ratio to the perceptron 0.93 [0.79, 1.10] on G(200, 0.0625), 0.99 [0.83, 1.13] on BA(300, 8)), 19% more on BA(250, 8), and is never faster. The bipartite model scores a graph that grows with the instance: its time per node rises from 3.3 to 3.8 ms, and it is slower than `relpscost` from 250 vertices on (1.6 times at 300).

## Two more baselines

Two checks on the test sets (SCIP seed 0, 20 instances each, all solved; results in `experiments/*/results/test_pscost.csv` and `test_learned_*_default.csv`) tell what the learned rule's gain is made of. Shifted geometric means; time per node is the total time over the total number of nodes:

| Rule | Settings | Erdős–Rényi nodes | time | ms per node | Barabási–Albert nodes | time | ms per node |
|---|---|---|---|---|---|---|---|
| `pscost` | study | 6,955 | 4.27 s | 0.57 | 3,186 | 5.53 s | 1.43 |
| `relpscost` | study | 3,596 | 3.86 s | 0.96 | 863 | 5.96 s | 4.01 |
| learned rule | study | 2,679 | 2.69 s | 0.92 | 903 | 2.92 s | 2.39 |
| `relpscost` | default | 1,560 | 11.44 s | 6.95 | 492 | 9.29 s | 14.80 |
| learned rule | default | 1,372 | 7.09 s | 4.88 | 563 | 5.25 s | 8.07 |

`pscost` branches on pseudo-costs without ever running strong branching: it is the cheapest informed decision. The learned rule is faster than `pscost` on every instance (time ratio 0.63, 95% interval [0.58, 0.68], on Erdős–Rényi graphs; 0.52, [0.48, 0.57], on Barabási–Albert graphs) and explores 2.5 to 3 times fewer nodes (ratios 0.39 and 0.31). Its gain over `relpscost` is therefore not only the strong branching it saves: it recovers most of what strong branching tells, at a fraction of its cost. On Barabási–Albert graphs it builds trees of the size of `relpscost`'s with nodes 40% cheaper; on Erdős–Rényi graphs, trees 27% smaller at the same cost per node. Compared with `pscost`, computing the features and evaluating the model take about 0.35 ms per node on Erdős–Rényi graphs and 1 ms on Barabási–Albert graphs, some 40% of the learned rule's time per node (an estimate: the two rules do not solve the same nodes).

The learned rule was trained without cuts at the nodes. With SCIP's default settings, which separate cuts at the nodes, it keeps its lead over `relpscost` on every instance: time ratio 0.62 ([0.55, 0.69]) on Erdős–Rényi graphs and 0.56 ([0.49, 0.63]) on Barabási–Albert graphs, with 0.89 and 1.12 times the nodes. Branching and cutting look complementary rather than redundant. At this size, the cuts at the nodes halve the trees but multiply the time per node by five to seven, so that both rules are slower with the default settings than with the study settings.

## Cutting planes at the nodes

The study settings separate cuts at the root only, so that branching is measured alone. SCIP's default settings also separate at the nodes, which halves the trees but makes SCIP slower at the training sizes (previous section). `experiments/cuts/run_ablation.sh` measures which separators are worth calling at the nodes. It runs `mis-benchmark` with SCIP's default settings and one of the parameter files of `experiments/cuts/settings/` (`--parameters`), SCIP seed 0, one run at a time on an idle machine, on the 20 test instances of each family and the 10 instances of each larger set; every run is solved, and the tables are in `experiments/cuts/results/`. The configurations differ from SCIP's default settings as follows:

- `no_node_gomory`: Gomory cuts at the root only;
- `zerohalf_every_node`: {0,½}-cuts (zero-half separator) at every node, every other separator at the root only;
- `oddcycle`: zero-half cuts at depths 10, 40 and 160 as by default (SCIP calls its separators of frequency 10 at depths that grow fourfold), the odd-cycle separator, off by default, at the same depths, every other separator at the root only.

Ratios to the study settings with `relpscost`, time (unshifted) · nodes (shifted by 100), geometric means of the per-instance ratios. With the study settings, `relpscost` takes 3.83 s and 3,596 nodes on G(125, 0.1), 13.1 s and 15,116 nodes on G(150, 0.083), 322 s and 388,752 nodes on G(200, 0.0625), 5.90 s and 863 nodes on BA(200, 8), 18.0 s and 5,498 nodes on BA(250, 8), 64.8 s and 22,174 nodes on BA(300, 8):

| Configuration | G(125, 0.1) | G(150, 0.083) | G(200, 0.0625) | BA(200, 8) | BA(250, 8) | BA(300, 8) |
|---|---|---|---|---|---|---|
| SCIP, default settings | 2.97 · 0.45 | 2.19 · 0.32 | 0.98 · 0.24 | 1.55 · 0.61 | 1.60 · 0.43 | 1.10 · 0.28 |
| `no_node_gomory` | 0.95 · 0.42 | 0.84 · 0.34 | 0.60 · 0.23 | 0.95 · 0.62 | 0.96 · 0.40 | 0.77 · 0.30 |
| `zerohalf_every_node` | 1.02 · 0.34 | 0.89 · 0.23 | 0.71 · 0.14 | 0.99 · 0.49 | 0.93 · 0.29 | 0.84 · 0.17 |
| `oddcycle` | 1.01 · 0.33 | 0.93 · 0.25 | 0.55 · 0.14 | 1.03 · 0.43 | 0.85 · 0.19 | 0.68 · 0.12 |
| learned rule, study settings | 0.69 · 0.75 | 0.77 · 0.71 | 0.97 · 0.82 | 0.48 · 1.04 | 0.63 · 0.76 | 0.83 · 0.89 |
| learned rule, `no_node_gomory` | 0.63 · 0.38 | 0.56 · 0.27 | 0.48 · 0.20 | 0.44 · 0.68 | 0.47 · 0.32 | 0.49 · 0.22 |

The reference runs (study settings, default settings, learned rule with the study settings) are those of the previous sections, made on other days. On the 5 instances of G(150, 0.083) and BA(250, 8) where they were made again, the trees were the same and the times 1 to 15% shorter (7 and 3% on average): a difference of a few percent with a reference is not significant, and the conclusions below do not rest on one. The [final run](#final-run) made every configuration of this table but `zerohalf_every_node` again in one session: the trees are identical and the times of SCIP's configurations within 3%.

**Gomory cuts at the nodes cost time and save nothing.** Without them, the trees keep their size (nodes of `no_node_gomory` over those of the default settings: 0.94 to 1.05, every interval but one containing 1) and the time falls by 30 to 68%, on every instance (time ratio 0.32 [0.30, 0.34] on G(125, 0.1), up to 0.70 [0.64, 0.76] on BA(300, 8)). This is a setting to change once, not a decision to learn.

**Cuts at the nodes pay off more as the graphs grow.** They make the trees 1.6 to 8 times smaller, but at the training sizes they cost about what they save: without Gomory cuts at the nodes, every configuration takes about the time of the study settings (0.95 to 1.03) on G(125, 0.1) and BA(200, 8). On the larger sets they are faster: 0.84 to 0.93 of the study time on G(150, 0.083), 0.55 to 0.71 on G(200, 0.0625), 0.68 to 0.84 on BA(300, 8). The zero-half separator does the work at the nodes. On a pilot (5 instances of G(150, 0.083) and BA(250, 8)), the cut pool alone keeps 60 and 84% of the study settings' nodes, and zero-half cuts at depths 10, 40 and 160 bring this down to 34 and 31%; zero-half cuts every 10 levels and clique cuts at every node (SCIP: root only) are within the noise of 5 instances in time (0.79 to 0.97 of the study time for all the variants). The odd-cycle separator gives the smallest trees on Barabási–Albert graphs and the best time on the three largest sets, G(200, 0.0625), BA(250, 8) and BA(300, 8); `no_node_gomory` is the fastest on the smaller ones.

**The best configuration depends on the instances, but choosing it per instance would gain little.** The per-instance best of the five configurations with `relpscost` (study settings, default settings, `no_node_gomory`, `zerohalf_every_node`, `oddcycle`) is 1 to 7% faster than the best single one of each set, an optimistic figure since it takes the minimum of five noisy times. At the training sizes, `oddcycle` takes the time of the study settings with two to three times fewer nodes: over a whole instance, the cost of the cuts and their savings balance out, which leaves open where in the tree they pay off.

**The learned rule and the cuts at the nodes add up.** With `no_node_gomory`, the learned rule is the fastest configuration on every set, at 0.44 to 0.63 of the study time and 0.46 to 0.87 of the time of the best configuration with `relpscost` (faster on every instance of the largest sets). Its lead over `relpscost` fades much less with the size of the graphs. Time ratio to `relpscost`, both with `no_node_gomory`: 0.66 [0.61, 0.71], 0.67 [0.60, 0.74] and 0.81 [0.75, 0.86] on Erdős–Rényi graphs of 125, 150 and 200 vertices (0.69, 0.77 and 0.97 with the study settings), 0.46 [0.42, 0.51], 0.49 [0.45, 0.53] and 0.64 [0.54, 0.78] on Barabási–Albert graphs of 200, 250 and 300 vertices (0.48, 0.63 and 0.83). A likely reason: the cuts add rows to the node LPs, which makes every strong branching LP of `relpscost` dearer, while a learned decision costs the same. On the larger sets, the two gains combine better than their product (0.48 against 0.97 × 0.60 = 0.58 on G(200, 0.0625), 0.49 against 0.83 × 0.77 = 0.64 on BA(300, 8)), with a model trained without cuts at the nodes and not retrained.

## Cut selection at the root

At each round of the root's cut loop, the separators find more cuts than SCIP adds to the LP. SCIP's selector (`hybrid`) scores them mostly by efficacy (how far the cut is from the LP solution), with small weights on parallelism to the objective and integer support, and skips the cuts too parallel to those already taken. The lookahead expert of Paulus et al. (2022), `--cut-selector lookahead` (see [command-line-tools.md](command-line-tools.md#mis-benchmark-evaluating-branching-rules)), scores each candidate by the increase of the LP bound when it alone is added, and takes the cuts in that order with the same parallelism filter. It is to cut selection what full strong branching is to branching: too slow to use, but it tells what a better selection is worth. Runs stopped after the root (`limits/nodes = 1`) give the bound at the end of SCIP's root; same instances, settings and seed as above, ratios to the study settings with SCIP's selector:

| Instances | gap closed at the root, SCIP · lookahead | cuts in the LP | candidates raising the bound alone | time | nodes |
|---|---|---|---|---|---|
| G(125, 0.1) | 0.728 · 0.730 | 194 · 197 | 40% of 1,151 | 1.61 [1.49, 1.74] | 1.14 [0.99, 1.31] |
| G(150, 0.083) | 0.709 · 0.704 | 218 · 220 | 44% of 1,177 | 1.29 [1.11, 1.49] | 0.97 [0.81, 1.16] |
| G(200, 0.0625) | 0.663 · 0.662 | 252 · 251 | 42% of 1,171 | 0.96 [0.86, 1.07] | 0.94 [0.84, 1.07] |
| BA(200, 8) | 0.790 · 0.786 | 232 · 236 | 53% of 1,295 | 1.93 [1.74, 2.14] | 1.11 [0.92, 1.36] |
| BA(250, 8) | 0.747 · 0.749 | 278 · 281 | 62% of 1,327 | 1.57 [1.47, 1.67] | 1.15 [0.97, 1.36] |
| BA(300, 8) | 0.726 · 0.725 | 323 · 325 | 52% of 1,418 | 1.46 [1.22, 1.69] | 1.24 [1.04, 1.42] |

The gap closed is (first LP bound − bound at the end of the root) / (first LP bound − optimum); the first LP bound is $`n/2`$, reached by $`x = ½`$ everywhere.

The expert closes the same share of the gap as SCIP's selector on every set, within 0.005, with as many cuts in the LP. Candidates are not lacking: 40 to 62% of them raise the bound on their own. The trees are no smaller (node ratios between 0.94 and 1.24, every interval but one containing 1), and the expert's LP solves make the runs 1.3 to 1.9 times slower, except on G(200, 0.0625), where they are a small part of five minutes of solving. With cuts at the nodes (`no_node_gomory`, the expert at the root only), the result is the same: time ratio 1.11 to 1.99, node ratio 0.98 to 1.19.

The reason is the cut loop. At the root, SCIP separates until the bound stalls, with no limit on the number of rounds: which cuts enter at each round changes the path of the bound, not where it ends, which is set by what the separators can find. Paulus et al. measured their expert after 30 rounds of one cut each, where the choice of every cut counts. Here the loop runs to its end, and the root takes 0.4 to 18% of the solving time with the study settings (the larger the graph, the smaller its share), so that even a selection reaching the same bound in fewer rounds would save little. For this problem and this formulation, there is nothing to learn in the selection of the cuts at the root: the decision that matters is where to separate in the tree ([cutting planes at the nodes](#cutting-planes-at-the-nodes) and next section).

## Where to separate in the tree

At the training sizes, odd-cycle cuts at the nodes take the time of the study settings with three times fewer nodes ([cutting planes at the nodes](#cutting-planes-at-the-nodes)): over a whole instance, what the cuts cost and what they save balance out. Two experiments look at where in the tree they pay off, with the protocol of the cut ablation (SCIP's default settings and a parameter file of `experiments/cuts/settings/`, `relpscost`, SCIP seed 0, the 20 test instances of G(125, 0.1) and BA(200, 8), every run solved). Their runs wrote a log of every node (`--node-log-dir`, [data-format.md](data-format.md#node-logs)); `experiments/cuts/compare_configs.py` computes the ratios of their tables.

### Which mechanism makes the trees smaller

`EXPERIMENT=node_mechanisms` adds four configurations to those of the ablation; like them, they call Gomory and the other separators SCIP uses below the root at the root only:

- `pool_nodes`: no separator at the nodes, only the cut pool (the cuts found so far, separated again; SCIP: every 10 levels); `pool_every_node`: the cut pool at every node;
- `zerohalf_local_every_node`: zero-half cuts at every node, local cuts allowed at every node (SCIP: only at the nodes of best bound);
- `oddcycle_every_node`: odd-cycle cuts at every node, zero-half cuts as by default.

Ratios to the study settings, time (unshifted) · nodes (shifted by 100), with 95% paired bootstrap intervals. With the study settings, `relpscost` takes 3.78 s and 3,596 nodes on G(125, 0.1), 7.14 s and 863 nodes on BA(200, 8):

| Configuration | G(125, 0.1), time | nodes | BA(200, 8), time | nodes |
|---|---|---|---|---|
| `no_node_gomory` | 0.94 [0.91, 0.99] | 0.42 | 0.98 [0.94, 1.01] | 0.62 |
| `pool_nodes` | **0.89** [0.86, 0.92] | 0.63 | 1.00 [0.98, 1.02] | 0.90 |
| `pool_every_node` | 0.95 [0.89, 1.00] | 0.63 | 1.00 [0.93, 1.10] | 0.83 |
| `zerohalf_every_node` | 1.01 [0.97, 1.04] | 0.34 | 1.02 [0.98, 1.06] | 0.49 |
| `zerohalf_local_every_node` | 1.21 [1.14, 1.29] | 0.33 | 1.15 [1.03, 1.26] | 0.49 |
| `oddcycle` | 1.00 [0.95, 1.05] | 0.33 | 1.05 [0.99, 1.12] | 0.43 |
| `oddcycle_every_node` | 1.56 [1.45, 1.69] | **0.15** | 1.36 [1.18, 1.53] | **0.22** |

The cut pool alone, at depths 10, 20, 30…, is the fastest configuration on Erdős–Rényi graphs, with trees 1.6 times smaller than the study settings'; separating it at every node gives no smaller trees. Odd-cycle cuts at every node give trees 4 to 7 times smaller, at 1.4 to 1.6 times the time. Local zero-half cuts cost time and save no node.

The node logs of the configurations that separate at every node tell what each cut loop below the root did: it pruned the node (the first LP did not reach the cutoff bound, the cut loop did), raised its bound without pruning it, or left it unchanged (`experiments/cuts/analyze_node_logs.py`, outputs in `experiments/cuts/results/node_mechanisms/analysis/`). With odd-cycle cuts at every node, the cut loop takes 49% of the time spent on the nodes on G(125, 0.1) and 27% on BA(200, 8):

| Loops of `oddcycle_every_node` | G(125, 0.1): loops · loop time | BA(200, 8): loops · loop time |
|---|---|---|
| pruned the node | 16% · 8% | 14% · 8% |
| raised the bound (median: 15% and 11% of the gap to the cutoff) | 73% · 89% | 71% · 89% |
| bound unchanged | 10% · 2% | 16% · 3% |

With zero-half cuts at every node, 85 to 87% of the loops leave the bound unchanged, and take 43 to 44% of the loop time.

**The loops that prune are cheap and can be told apart before separating.** The gap between the cutoff bound and the LP bound after the node's first LP tells them from the others with an AUC of 0.90 on both families; the depth does not (0.52 to 0.54). Separating only where this gap is at most 0.5 (the same threshold on both families) would keep 80% of the pruning loops with 27% of the loops and 13% of the loop time; a logistic regression on six features (gap, depth, distance to the global lower bound, fractional variables, share of them at ½, iterations of the first LP), trained on 10 instances and measured on the 10 others, needs 8.5% (Erdős–Rényi) and 12% (Barabási–Albert) of the loop time for 80%, little more than the gap alone. SCIP's own filter does the opposite: `separating/maxbounddist` separates only at the nodes whose bound is close to the global lower bound, far from the cutoff bound, where the loops seldom prune.

These figures are measured on the tree that separates everywhere: a node whose loop is skipped is branched on, and its cuts do not enter the pool. They tell what a gate could keep, not what it would gain.

### A separation gate

`src/cuts/MISSeparationGate.c` makes that rule a SCIP plugin: a separator that finds no cuts, called first at every node, which lets the odd-cycle separator run at the node only when the gap after the first LP is at most `separating/misgate/maxgap` ([command-line-tools.md](command-line-tools.md#mis-benchmark-evaluating-branching-rules)). `EXPERIMENT=node_gate` compares it, with thresholds 0.25, 0.5 and 1 (`oddcycle_gate025`, `oddcycle_gate050`, `oddcycle_gate100`), to the configurations of the previous experiment, made again in the same session. Ratios to the study settings as above; the last column is the share of the nodes with a cut loop where the gate let the odd-cycle separator run:

| Configuration | G(125, 0.1), time | nodes | BA(200, 8), time | nodes | odd-cycle cuts at |
|---|---|---|---|---|---|
| `pool_nodes` | **0.91** [0.87, 0.95] | 0.63 | 0.97 [0.94, 1.01] | 0.90 | no node |
| `no_node_gomory` | 0.94 [0.89, 0.99] | 0.42 | 0.97 [0.93, 1.00] | 0.62 | no node |
| `oddcycle` | 1.02 [0.97, 1.07] | 0.33 | 1.03 [0.96, 1.12] | 0.43 | depths 10, 40, 160 |
| `oddcycle_gate025` | 0.99 [0.93, 1.05] | 0.32 | 1.05 [0.97, 1.13] | 0.45 | 18% · 16% |
| `oddcycle_gate050` | 1.01 [0.96, 1.07] | 0.27 | 1.06 [0.99, 1.14] | 0.40 | 25% · 23% |
| `oddcycle_gate100` | 1.09 [1.01, 1.17] | 0.22 | 1.09 [1.00, 1.20] | 0.33 | 42% · 38% |
| `oddcycle_every_node` | 1.55 [1.41, 1.69] | **0.15** | 1.29 [1.15, 1.43] | **0.22** | every node |

The configurations made again explored the same trees as in the previous experiment, so the gate, when off, changes nothing. The times of this session were about 1.65 times those of the previous one on every instance and configuration (the state of the host machine): the ratios, made within one session with the configurations interleaved on each instance, are comparable; the times in seconds are not.

**The gate does what it is meant to, but the loops it skips were worth half of the tree reduction.** With a threshold of 0.5, the odd-cycle separator runs at a quarter of the nodes, and the gate takes 35% (Erdős–Rényi) and 18% (Barabási–Albert) less time than separating at every node. Its trees are, however, 1.8 times larger (900 nodes against 453 on G(125, 0.1)): the loops that raise the bound without pruning, which the node logs could not value, help the descendants of the node and fill the cut pool. The three thresholds move along the same trade-off between nodes and time as the fixed configurations, and none is faster than the study settings or `oddcycle`; the cut pool alone stays the fastest on Erdős–Rényi graphs, and on Barabási–Albert graphs every configuration but the two that separate the most is within the noise.

At the training sizes, a decision per node that aims at the nodes the cut loop prunes does not pay, and a model trained to recognize them would learn the wrong target. A decision that pays would have to value the bound gained for the descendants of the node, which requires counterfactual runs. Where cuts at the nodes do pay, on the larger sets (G(200, 0.0625), BA(300, 8)), the gate has not been measured.

## Clique formulation

`src/problems/MIS.cpp` writes one constraint x_u + x_v ≤ 1 per edge, whose LP relaxation is weak: x = 1/2 everywhere is feasible, and the first LP bound is n/2 on every instance. The MIS instances of the literature (Gasse et al. 2019, Ecole, and the learning-to-cut papers built on them) use a clique formulation instead: a greedy partition of the edges into cliques, each written x(K) ≤ 1. Their figures are therefore not comparable with ours. SCIP can make that change itself: it upgrades the edge constraints to set packing constraints, and `constraints/setppc/cliquelifting` (off by default) merges them into cliques in presolve.

`EXPERIMENT=clique_lifting` adds that parameter to five configurations of the cut ablation (`cliquelifting.set`, `no_node_gomory_cliquelifting.set`, `oddcycle_cliquelifting.set` in `experiments/cuts/settings/`) and runs them with the unlifted ones, the ten configurations interleaved on each instance, with the protocol above, on G(125, 0.1), BA(200, 8) (20 test instances each), G(150, 0.083), BA(250, 8), G(200, 0.0625) and BA(300, 8) (10 each). The first four sets were made in one session; the last two in two sessions (the first four instances of G(200, 0.0625), then the rest overnight), the ten configurations of an instance always in the same one. Every run is solved, and both formulations find the same optimum on all 80 instances. The unlifted configurations explored the same trees as in the earlier experiments.

The lifting lowers the first LP bound by about a quarter (62.5 → 42.7 on G(125, 0.1), 100 → 74.7 on BA(200, 8)), but the root cut loop, which stops at stagnation, nearly makes up the difference: after the root cuts, the bounds differ by 0.3 to 1.4 only (41.6 against 41.3 on G(125, 0.1), 70.1 against 69.7 on G(200, 0.0625), with the study settings). The gain is below the root, where the clique constraints stay in every node LP while root cuts age out of the LP, and where those LPs have fewer rows.

Ratio of each lifted configuration to the same configuration unlifted, time (unshifted) · nodes (shifted by 100), with 95% bootstrap intervals:

| Configuration | G(125, 0.1) | BA(200, 8) | G(150, 0.083) | BA(250, 8) | G(200, 0.0625) | BA(300, 8) |
|---|---|---|---|---|---|---|
| study | 0.77 [0.73, 0.81] · 0.38 | 0.84 [0.78, 0.89] · 0.81 | 0.62 [0.51, 0.75] · 0.43 | 0.84 [0.78, 0.91] · 0.80 | 0.56 [0.50, 0.62] · 0.45 | 0.75 [0.66, 0.85] · 0.70 |
| `no_node_gomory` | 0.94 [0.90, 0.98] · 0.64 | 0.89 [0.82, 0.96] · 0.93 | 0.83 [0.74, 0.91] · 0.67 | 0.84 [0.75, 0.93] · 1.01 | 0.89 [0.77, 1.03] · 0.93 | 0.78 [0.69, 0.89] · 0.83 |
| `oddcycle` | 0.89 [0.84, 0.93] · 0.64 | 0.83 [0.77, 0.88] · 0.73 | 0.81 [0.73, 0.90] · 0.72 | 0.81 [0.72, 0.92] · 0.87 | 0.78 [0.75, 0.82] · 0.86 | 0.78 [0.69, 0.88] · 0.75 |
| learned, study | 0.69 [0.65, 0.73] · 0.45 | 0.83 [0.77, 0.90] · 0.69 | 0.66 [0.58, 0.75] · 0.46 | 0.81 [0.72, 0.91] · 0.77 | 0.51 [0.45, 0.58] · 0.39 | 0.78 [0.67, 0.90] · 0.73 |
| learned, `no_node_gomory` | 0.89 [0.83, 0.96] · 0.67 | 0.88 [0.83, 0.94] · 0.79 | 0.92 [0.79, 1.08] · 0.77 | 0.96 [0.87, 1.05] · 1.06 | 0.80 [0.74, 0.89] · 0.76 | 0.78 [0.66, 0.90] · 0.94 |

Ratio to the study settings with `relpscost` (unlifted), same notation:

| Configuration | G(125, 0.1) | BA(200, 8) | G(150, 0.083) | BA(250, 8) | G(200, 0.0625) | BA(300, 8) |
|---|---|---|---|---|---|---|
| study, lifted | 0.77 · 0.38 | 0.84 · 0.81 | 0.62 · 0.43 | 0.84 · 0.80 | 0.56 · 0.45 | 0.75 · 0.70 |
| `oddcycle`, lifted | 0.90 · 0.21 | 0.88 · **0.31** | 0.77 · **0.18** | 0.71 · **0.16** | 0.44 · **0.12** | 0.53 · **0.09** |
| learned, `no_node_gomory` | 0.63 · 0.38 | 0.46 · 0.68 | 0.58 · 0.27 | 0.49 · 0.32 | 0.49 · 0.20 | 0.49 · 0.22 |
| learned, study, lifted | **0.48** · 0.33 | **0.40** · 0.72 | **0.50** · 0.32 | 0.51 · 0.58 | 0.49 · 0.32 | 0.65 · 0.65 |
| learned, `no_node_gomory`, lifted | 0.56 · **0.26** | **0.40** · 0.53 | 0.54 · 0.21 | **0.46** · 0.34 | **0.39** · 0.15 | **0.38** · 0.21 |

With the study settings, `relpscost` takes 316 s and 388,752 nodes on G(200, 0.0625), 64.2 s and 22,174 nodes on BA(300, 8), as in the earlier sessions.

**The lifting speeds up every configuration, the learned branching rule included, at every size.** It saves the most where no separator works at the nodes (study settings: 0.56 to 0.84 of the time, the most on G(200, 0.0625)), and less where node cuts already strengthen the node LPs (`no_node_gomory`, learned with `no_node_gomory`: 0.78 to 0.96, not significant in three cases out of twelve): the clique constraints and the node cuts partly do the same work.

**The learned rule with `no_node_gomory`, lifted, is the fastest configuration measured so far.** It takes 0.39 and 0.38 of the time of the study settings on the two largest sets, against 0.49 unlifted, and 0.40 to 0.56 at the smaller sizes. At the training sizes, the learned rule with the study settings, lifted, is as fast or faster (0.48 against 0.56 on G(125, 0.1)), but it falls behind as the instances grow (0.65 against 0.38 on BA(300, 8)), where cuts at the nodes pay the most. The model was trained on the edge formulation and its features were computed on it; it keeps its lead over `relpscost` after the lifting: with the study settings, lifted, it takes 0.63, 0.47, 0.80, 0.60, 0.88 and 0.87 of the time of `relpscost`, lifted, on the six sets (0.69, 0.48, 0.75, 0.63, 0.97 and 0.83 unlifted).

These are single runs (SCIP seed 0). Before comparing with the figures of the literature, one would also need its density and sizes: BA with affinity 4, sparser than ours, on 500 to 1500 vertices. A test on three BA(500, 4) instances (default settings, `relpscost`) solved them in 2 to 14 s and 1 to 265 nodes with either formulation, as easy as reported there: at equal size, density makes the instances hard more than the number of vertices. [Setting of Gasse et al.](#setting-of-gasse-et-al-2019) makes that comparison.

### The learned rule with odd-cycle cuts

On the largest sets, the fastest configuration without a learned part is `oddcycle`, lifted, which had not been run with the learned rule. `EXPERIMENT=learned_oddcycle` adds `learned_oddcycle_cliquelifting` and runs it in one session with `oddcycle_cliquelifting` and `learned_no_node_gomory_cliquelifting`, interleaved on each instance, on the six sets. Every run is solved; the two configurations made again explored the same trees as before, and their times moved by less than 1%.

Ratio of the learned rule with `oddcycle`, lifted, to three configurations, time (unshifted, 95% bootstrap interval) · nodes (shifted by 100). The first column changes only the branching rule; the last one comes from other sessions:

| Set | `oddcycle`, lifted (`relpscost`) | learned, `no_node_gomory`, lifted | SCIP default |
|---|---|---|---|
| G(125, 0.1) | 0.64 [0.59, 0.70] · 1.09 | 1.02 [0.94, 1.12] · 0.90 | 0.19 · 0.51 |
| BA(200, 8) | 0.43 [0.39, 0.47] · 1.14 | 0.93 [0.87, 0.99] · 0.66 | 0.23 · 0.58 |
| G(150, 0.083) | 0.66 [0.62, 0.70] · 0.82 | 0.94 [0.84, 1.07] · 0.72 | 0.22 · 0.46 |
| BA(250, 8) | 0.47 [0.42, 0.52] · 0.85 | 0.72 [0.64, 0.80] · 0.40 | 0.20 · 0.32 |
| G(200, 0.0625) | 0.74 [0.69, 0.81] · 0.79 | 0.83 [0.73, 0.93] · 0.61 | 0.33 · 0.38 |
| BA(300, 8) | 0.50 [0.46, 0.56] · 0.86 | 0.69 [0.62, 0.76] · 0.37 | 0.24 · 0.27 |

**In the best configuration of SCIP, replacing the branching rule alone by the learned one saves 26 to 57% of the time on every set**, about half on Barabási–Albert graphs. Its trees are slightly larger at the training sizes and smaller beyond. The gain comes from cheaper nodes (no strong branching) on Barabási–Albert graphs and at the training sizes, but from the smaller tree on G(200, 0.0625) (see [Where the time goes](#where-the-time-goes)). The learned rule with `oddcycle`, lifted, is the fastest configuration measured: as fast as the learned rule with `no_node_gomory`, lifted, on the two smaller Erdős–Rényi sets, faster on the four others. With the learned rule, odd-cycle cuts at the nodes pay at every size. It takes 0.19 to 0.33 of the time of SCIP with its default settings, of which the learned branching rule accounts for a factor of 1.35 to 2.3 and the separator settings and the lifting for the rest.

The configuration was chosen on the test instances; the validation instances confirm it ([On the validation instances](#on-the-validation-instances)).

## Where the time goes

The ratios above say how much faster a configuration is, not where its time goes. `mis-benchmark --statistics-dir DIR` writes SCIP's statistics of every run as JSON (`SCIPprintStatisticsJson`), and the learned rule measures the time it spends computing features and evaluating its model (columns `features_seconds` and `inference_seconds`). The experiment runs three configurations, interleaved on each instance, in one session with nothing else running on the machine, on the six sets:

    EXPERIMENT=time_profile STATISTICS=1 TIME_LIMIT=3600 \
    SETS=er125,ba200,er150,ba250,er200,ba300 \
    CONFIGS=default,oddcycle_cliquelifting,learned_oddcycle_cliquelifting \
        bash experiments/cuts/run_ablation.sh

The three configurations are SCIP default, `oddcycle`, lifted (the fastest configuration of SCIP) and the learned rule with `oddcycle`, lifted (the same, with the learned branching rule). All 240 runs are solved. `experiments/profile/time_breakdown.py` splits the solving time of each run into parts that do not overlap and writes them to `time_breakdown.csv`:

- **LP**: LP solves of the nodes (first LP and resolves of the cut loop);
- **SB**: LP solves of strong branching, and the check of the solutions it finds;
- **branching**: the rest of the branching rule (scores, pseudo-costs);
- **ML**: features and inference of the learned rule;
- **Gomory**, **other cuts**: the separators (odd-cycle, zero-half, aggregation, clique, cut pool), the separation of the constraint handlers and the cut selector;
- **heuristics**: primal heuristics, their diving LPs included;
- **rest**: presolve (the lifting included), propagation, conflict analysis and the time no part accounts for, at most 5.2%.

Share of each part in the solving time, in % (mean over the instances of the per-instance shares), and mean solving time:

| Set | Configuration | Time (s) | LP | SB | Gomory | other cuts | ML | heuristics | branching | rest |
|---|---|---|---|---|---|---|---|---|---|---|
| G(125, 0.1) | SCIP default | 9.9 | 15 | 11 | 58 | 7 | – | 4 | 2 | 3 |
|  | `oddcycle`, lifted | 3.5 | 24 | 41 | 5 | 17 | – | 5 | 4 | 5 |
|  | learned, `oddcycle`, lifted | 2.3 | 34 | – | 7 | 24 | 8 | 21 | 0.1 | 6 |
| BA(200, 8) | SCIP default | 10.8 | 14 | 33 | 39 | 5 | – | 3 | 4 | 2 |
|  | `oddcycle`, lifted | 5.4 | 14 | 62 | 6 | 9 | – | 2 | 3 | 3 |
|  | learned, `oddcycle`, lifted | 2.4 | 34 | – | 14 | 20 | 6 | 19 | – | 7 |
| G(150, 0.083) | SCIP default | 30.1 | 21 | 6 | 56 | 7 | – | 5 | 1 | 3 |
|  | `oddcycle`, lifted | 10.3 | 40 | 21 | 2 | 19 | – | 9 | 3 | 5 |
|  | learned, `oddcycle`, lifted | 6.6 | 46 | – | 3 | 22 | 9 | 14 | 0.1 | 6 |
| BA(250, 8) | SCIP default | 31.4 | 27 | 20 | 39 | 6 | – | 3 | 3 | 3 |
|  | `oddcycle`, lifted | 13.4 | 33 | 45 | 3 | 11 | – | 3 | 2 | 3 |
|  | learned, `oddcycle`, lifted | 6.6 | 52 | – | 7 | 14 | 7 | 15 | – | 5 |
| G(200, 0.0625) | SCIP default | 394.2 | 48 | 4 | 31 | 5 | – | 4 | 2 | 6 |
|  | `oddcycle`, lifted | 180.0 | 69 | 8 | 0.2 | 9 | – | 6 | 2 | 6 |
|  | learned, `oddcycle`, lifted | 130.4 | 69 | – | 0.2 | 9 | 11 | 5 | 0.1 | 6 |
| BA(300, 8) | SCIP default | 79.5 | 41 | 16 | 28 | 6 | – | 4 | 2 | 3 |
|  | `oddcycle`, lifted | 39.9 | 45 | 36 | 1 | 11 | – | 3 | 2 | 2 |
|  | learned, `oddcycle`, lifted | 20.1 | 65 | – | 3 | 11 | 7 | 11 | – | 4 |

**The part that dominates the time is not the same in every configuration and at every size.** In SCIP default, it is Gomory cuts at the nodes (56 to 58% on the two smaller Erdős–Rényi sets), whose share falls as the instances grow while the node LPs take over (15 → 48% on Erdős–Rényi graphs). Once node Gomory cuts are off, strong branching dominates at the training sizes (41% on G(125, 0.1), 62% on BA(200, 8)); its share falls quickly with the size on Erdős–Rényi graphs (8% on G(200, 0.0625), where the node LPs take 69%) and slowly on Barabási–Albert graphs (36% on BA(300, 8)). The learned rule removes strong branching and the rest of the branching rule, for 6 to 11% of its time in features and inference.

**The parts the learned rule does not touch have different shares in the two lifted `oddcycle` configurations, for three reasons.**

1. *The shares are taken over a smaller total.* Removing strong branching shrinks the solving time, so the same seconds weigh more. On BA(200, 8), the node LPs take 1.00 and 0.94 s, Gomory 0.27 s in both, the other cuts 0.54 and 0.48 s: nearly the same seconds, but shares that double (14 → 34%, 6 → 14%, 9 → 20%) because the mean time falls from 5.4 to 2.4 s.
2. *The tree is not the same.* The learned rule branches on other variables and explores another number of nodes. An LP costs nearly the same per node with either rule (1 to 13% less with the learned rule), so the time of the node LPs follows the number of nodes.
3. *One heuristic runs more often.* On the five sets other than G(200, 0.0625), distribution diving runs 1.9 to 6.6 times per instance with the learned rule against 0 to 3.9 with `relpscost`, and its dives last longer: 0.13 to 0.29 s per instance against at most 0.02 s. That is most of the increase of the heuristics' time on the smaller sets (0.15 of 0.26 s on G(125, 0.1)); their share rises to 15 to 21% mostly because the total is smaller. On G(200, 0.0625), it runs as often with both rules. SCIP calls it at the end of a plunge, at some depths only (frequency 10, offset 3), which depends on the shape of the tree; this cause is not checked. In the runs looked at, its dives found solutions but never the best one.

Mean per instance, with `relpscost` → with the learned rule (both `oddcycle`, lifted):

| Set | Nodes | LP time per node (ms) | Node LPs (s) | Distribution diving calls | Distribution diving (s) |
|---|---|---|---|---|---|
| G(125, 0.1) | 826 → 821 | 1.06 → 0.96 | 0.9 → 0.8 | 0.5 → 4.3 | 0.00 → 0.15 |
| BA(200, 8) | 338 → 323 | 2.95 → 2.90 | 1.0 → 0.9 | 0.0 → 1.9 | 0.00 → 0.13 |
| G(150, 0.083) | 2,972 → 2,290 | 1.44 → 1.36 | 4.3 → 3.1 | 3.9 → 6.6 | 0.02 → 0.23 |
| BA(250, 8) | 1,041 → 834 | 4.72 → 4.43 | 4.9 → 3.7 | 0.2 → 2.4 | 0.00 → 0.21 |
| G(200, 0.0625) | 72,372 → 51,436 | 1.80 → 1.78 | 130.5 → 91.4 | 21.3 → 21.1 | 0.27 → 0.57 |
| BA(300, 8) | 2,509 → 1,967 | 7.97 → 6.93 | 20.0 → 13.6 | 0.7 → 3.1 | 0.02 → 0.29 |

**Where the learned rule saves time.** Change of the mean solving time, in seconds, from `oddcycle`, lifted, with `relpscost` to the same with the learned rule (ratio of the means in parentheses); the branching rule column is strong branching and the rest of `relpscost` against the rest of the learned rule:

| Set | Total | Branching rule | Features and inference | Node LPs | Heuristics | Other parts |
|---|---|---|---|---|---|---|
| G(125, 0.1) | −1.23 (0.65) | −1.49 | +0.18 | −0.09 | +0.26 | −0.09 |
| BA(200, 8) | −2.96 (0.45) | −3.25 | +0.16 | −0.06 | +0.28 | −0.09 |
| G(150, 0.083) | −3.65 (0.64) | −2.27 | +0.60 | −1.15 | −0.08 | −0.75 |
| BA(250, 8) | −6.74 (0.50) | −5.78 | +0.48 | −1.22 | +0.47 | −0.70 |
| G(200, 0.0625) | −49.6 (0.72) | −13.9 | +15.3 | −39.1 | −5.09 | −6.88 |
| BA(300, 8) | −19.8 (0.50) | −12.9 | +1.49 | −6.37 | +0.46 | −2.54 |

At the training sizes and on every Barabási–Albert set, the gain is the strong branching that the model replaces, for a tenth of its cost. On G(200, 0.0625), the model costs more than the strong branching it replaces (15.3 against 13.9 s): the whole gain comes from the smaller tree, 29% fewer nodes and 39 s less of node LPs. Replacing the same part by a learned one is therefore not worth the same everywhere: on the largest Erdős–Rényi graphs, the part to work on is the node LPs, or the cost of the inference, not the cost of the branching decisions.

These are single runs (SCIP seed 0). The three Erdős–Rényi sets have the same mean degree (about 12.4) and the three Barabási–Albert sets the same k = 8: only the size and the family change here; the density changes below.

### Along the density

`EXPERIMENT=density_profile` runs the same three configurations, with the same protocol, on graphs of fixed size and growing density: G(150, p) with a mean degree of 6 to 20 (p = 0.040 to 0.134), and BA(250, k) with k = 4 to 12, 10 instances per point (seeds 81–90, `data/instances/density/`, sets `er150_d*` and `ba250_k*` of `run_ablation.sh`), in one session. G(150, 0.083) and BA(250, 8) are the sets of the size experiment, made again: their times moved by less than 1%. All 360 runs are solved. One of them first failed: on a BA(250, 4) instance, presolve with clique lifting replaced a vertex variable by a multi-aggregation over no variable, that is a fixing, which the learned rule took for an unknown state; the rule now reads it as fixed, and the run was made again.

Ratio of the times (unshifted, 95% bootstrap interval) · nodes (shifted by 100):

| Set | Mean degree | SCIP default (s) | `oddcycle`, lifted / default | learned / default | learned / `oddcycle`, lifted |
|---|---|---|---|---|---|
| G(150, 0.040) | 6 | 1.0 | 0.98 [0.81, 1.23] · 0.77 | 0.52 [0.43, 0.64] · 1.00 | 0.53 [0.46, 0.61] · 1.29 |
| G(150, 0.054) | 8 | 6.7 | 0.43 [0.36, 0.51] · 0.59 | 0.25 [0.21, 0.29] · 0.61 | 0.57 [0.48, 0.68] · 1.03 |
| G(150, 0.067) | 10 | 14.7 | 0.35 [0.30, 0.41] · 0.49 | 0.20 [0.19, 0.23] · 0.45 | 0.58 [0.53, 0.64] · 0.92 |
| G(150, 0.083) | 12.4 | 28.3 | 0.35 [0.31, 0.39] · 0.57 | 0.23 [0.20, 0.26] · 0.46 | 0.65 [0.62, 0.69] · 0.82 |
| G(150, 0.094) | 14 | 36.2 | 0.35 [0.32, 0.38] · 0.52 | 0.25 [0.22, 0.28] · 0.46 | 0.72 [0.67, 0.78] · 0.88 |
| G(150, 0.114) | 17 | 66.2 | 0.31 [0.28, 0.34] · 0.41 | 0.21 [0.18, 0.24] · 0.30 | 0.68 [0.63, 0.73] · 0.74 |
| G(150, 0.134) | 20 | 81.6 | 0.29 [0.26, 0.31] · 0.40 | 0.18 [0.17, 0.19] · 0.27 | 0.63 [0.59, 0.68] · 0.67 |
| BA(250, 4) | 7.9 | 0.8 | 0.78 [0.52, 1.05] · 0.98 | 0.77 [0.53, 1.04] · 0.99 | 0.99 [0.96, 1.04] · 1.02 |
| BA(250, 6) | 11.7 | 5.6 | 0.76 [0.65, 0.88] · 0.71 | 0.27 [0.20, 0.37] · 0.66 | 0.35 [0.29, 0.47] · 0.94 |
| BA(250, 8) | 15.7 | 28.3 | 0.44 [0.39, 0.50] · 0.38 | 0.21 [0.19, 0.22] · 0.32 | 0.47 [0.42, 0.53] · 0.85 |
| BA(250, 10) | 19.2 | 94.9 | 0.46 [0.41, 0.52] · 0.46 | 0.24 [0.23, 0.25] · 0.31 | 0.52 [0.46, 0.57] · 0.67 |
| BA(250, 12) | 22.8 | 148.4 | 0.43 [0.38, 0.49] · 0.44 | 0.25 [0.21, 0.29] · 0.31 | 0.58 [0.52, 0.64] · 0.71 |

Share of the main parts, in % (as above):

| Set | default: Gomory | default: LP | `oddcycle`, lifted: SB | `oddcycle`, lifted: LP | learned: LP | learned: ML | learned: heuristics |
|---|---|---|---|---|---|---|---|
| G(150, 0.040) | 30 | 6 | 50 | 5 | 13 | 2 | 17 |
| G(150, 0.054) | 55 | 12 | 45 | 19 | 31 | 5 | 20 |
| G(150, 0.067) | 57 | 17 | 34 | 29 | 39 | 7 | 17 |
| G(150, 0.083) | 56 | 21 | 21 | 40 | 46 | 9 | 14 |
| G(150, 0.094) | 54 | 24 | 19 | 45 | 51 | 11 | 12 |
| G(150, 0.114) | 47 | 31 | 14 | 51 | 54 | 14 | 11 |
| G(150, 0.134) | 48 | 31 | 15 | 52 | 55 | 16 | 11 |
| BA(250, 4) | 63 | 4 | 1 | 4 | 4 | 0 | 6 |
| BA(250, 6) | 35 | 9 | 61 | 9 | 23 | 3 | 18 |
| BA(250, 8) | 39 | 27 | 45 | 33 | 52 | 7 | 15 |
| BA(250, 10) | 33 | 39 | 25 | 53 | 66 | 9 | 9 |
| BA(250, 12) | 30 | 43 | 21 | 55 | 67 | 12 | 7 |

Change of the mean solving time, in seconds, from `oddcycle`, lifted, with `relpscost` to the same with the learned rule (as above):

| Set | Total | Branching rule | Features and inference | Node LPs | Heuristics | Other parts |
|---|---|---|---|---|---|---|
| G(150, 0.040) | −0.52 (0.51) | −0.62 | +0.01 | +0.02 | +0.06 | +0.00 |
| G(150, 0.054) | −1.20 (0.60) | −1.45 | +0.09 | −0.03 | +0.22 | −0.03 |
| G(150, 0.067) | −2.30 (0.57) | −1.87 | +0.21 | −0.45 | +0.16 | −0.34 |
| G(150, 0.083) | −3.68 (0.64) | −2.28 | +0.60 | −1.16 | −0.08 | −0.76 |
| G(150, 0.094) | −3.46 (0.73) | −2.59 | +1.05 | −1.07 | −0.25 | −0.59 |
| G(150, 0.114) | −6.38 (0.69) | −3.21 | +2.03 | −2.87 | −1.09 | −1.24 |
| G(150, 0.134) | −8.85 (0.65) | −3.91 | +2.66 | −4.35 | −1.80 | −1.46 |
| BA(250, 4) | −0.01 (0.98) | −0.02 | +0.00 | +0.00 | 0.00 | +0.00 |
| BA(250, 6) | −3.17 (0.32) | −3.25 | +0.04 | −0.07 | +0.18 | −0.08 |
| BA(250, 8) | −6.80 (0.49) | −5.78 | +0.48 | −1.24 | +0.46 | −0.72 |
| BA(250, 10) | −23.9 (0.52) | −11.3 | +2.50 | −11.0 | −1.48 | −2.64 |
| BA(250, 12) | −31.3 (0.57) | −14.3 | +4.97 | −14.6 | −3.72 | −3.62 |

**The density moves the parts as the size does.** Instances get harder with the density on both families, steadily (SCIP default: 1.0 to 81.6 s on G(150, p), 0.8 to 148 s on BA(250, k)). In the best configuration of SCIP, strong branching dominates the sparse graphs (50% at degree 6, 61% at k = 6) and gives way to the node LPs as the density grows (strong branching 15 and 21%, node LPs 52 and 55% at the densest points). In SCIP default, Gomory cuts at the nodes dominate on Erdős–Rényi graphs at every density from degree 8 (47 to 57%); on Barabási–Albert graphs, the node LPs overtake them from k = 10.

**The cost of the model grows with the density**: features and inference take 2 to 16% of the time of the learned rule on Erdős–Rényi graphs and 0 to 12% on Barabási–Albert graphs. At degree 20, they take back 2.66 of the 3.91 s that the branching rule of SCIP cost.

**The gain of the learned rule changes in nature.** On sparse graphs, it is the branching rule it replaces, nearly alone: 0.35 of the time of the best configuration of SCIP on BA(250, 6), whose node LPs barely move. On dense graphs, its trees are smaller (0.67 to 0.74 of the nodes of `relpscost` at the densest points, against 1.29 at degree 6), and half of the gain comes from the node LPs: on BA(250, 12), −14.3 s of branching rule and −14.6 s of node LPs. Between the two, the ratio to the best configuration of SCIP stays between 0.47 and 0.73. On BA(250, 4), every configuration solves the instances at the root or nearly (1 to 3 nodes, under 1 s): there is nothing to learn there, and the best configuration of SCIP brings nothing over SCIP default at degree 6 either (0.98).

The density and the size thus lead to the same place: the denser or larger the graph, the less the time is in the branching decisions and the more it is in the node LPs, while the model costs more. Replacing the branching rule pays the most on sparse and small graphs; on dense and large ones, the next part to work on is the node LP, or the cost of the inference.

### Cheaper features and inference

A profile of the learned rule (gprof, G(150, 0.134)) put half of the time of its features and model in the adjacency tests of the triangle and clique features: a binary search in the sorted neighbour list, about 19,000 per node. Three changes, which leave every feature and every score the same to the bit:

- the feature graph carries an optional adjacency bit matrix (`MISFeatureGraph::adjacency_matrix`, built by `buildMISAdjacency` up to 8,192 vertices), tested in constant time;
- the triangles are counted over the pairs of fractional neighbours, f² / 2 tests, instead of scanning the whole neighbour list for each of them;
- the dense layers of the model compute four outputs at a time, each summed in the same order as before.

Learned rule with `oddcycle`, lifted, before and after the first and third changes, interleaved on each instance, on the first instances of five sets; the trees are the same on all 18 instances:

| Set | Instances | Time (sum, s) | Features (s) | Inference (s) | Features and inference, share of the time |
|---|---|---|---|---|---|
| G(125, 0.1) | 5 | 12.6 → 11.9 | 0.73 → 0.30 | 0.32 → 0.14 | 8.3% → 3.7% |
| BA(200, 8) | 5 | 9.7 → 9.5 | 0.38 → 0.14 | 0.12 → 0.05 | 5.1% → 2.0% |
| G(150, 0.134) | 3 | 53.0 → 47.2 | 6.80 → 2.41 | 1.71 → 0.75 | 16.1% → 6.7% |
| BA(250, 12) | 3 | 75.0 → 68.7 | 7.43 → 2.16 | 1.18 → 0.52 | 11.5% → 3.9% |
| G(200, 0.0625) | 2 | 152.2 → 142.6 | 11.22 → 4.78 | 4.87 → 2.14 | 10.6% → 4.9% |

The features cost 2.3 to 3.4 times less and the inference 2.3 times less; the solving time falls by 2 to 11%, the most on the densest sets, where the model cost the most. Counting the triangles over the pairs saves another 16 to 20% of the feature time on one instance of G(150, 0.134) and of BA(250, 12). The time profiles above were measured before these changes: the share of features and inference is now about 2 to 7% instead of 2 to 16%.

### Separator and heuristic settings for the learned rule

The separators and heuristics of `oddcycle`, lifted, were chosen with `relpscost`. With the learned rule, the time profile shows Gomory cuts taking up to half of the time on small, sparse graphs (root only, since node Gomory cuts are off), and distribution diving running more often than with `relpscost`. `EXPERIMENT=tuning_learned` tries three variants of the settings file: without distribution diving (`oddcycle_cliquelifting_nodive.set`), without the `gomory` separator, at the root too (`_nogomory.set`; `gomorymi` and `strongcg` still run at the root), and without both (`_nodive_nogomory.set`). The four learned configurations ran in one session, interleaved on each instance, on G(125, 0.1), BA(200, 8), G(150, 0.083), BA(250, 8), BA(300, 8) and on the sparse points G(150, 0.040), G(150, 0.054) and BA(250, 6); the same settings with `relpscost` (without distribution diving alone, which barely runs with `relpscost`) in a second session the same evening. All 700 runs are solved.

Ratio of the times (unshifted, 95% bootstrap interval) · nodes (shifted by 100):

| Set | learned, without Gomory / learned | learned, without both / learned | `relpscost`, without Gomory / `relpscost` | learned / `relpscost`, both with Gomory | learned / `relpscost`, both without Gomory and diving |
|---|---|---|---|---|---|
| G(150, 0.040) | 0.40 [0.36, 0.46] · 1.03 | 0.40 [0.36, 0.46] · 1.02 | 0.72 [0.59, 0.88] · 1.07 | 0.52 [0.46, 0.60] · 1.29 | 0.29 [0.25, 0.35] · 1.22 |
| G(150, 0.054) | 0.69 [0.60, 0.78] · 0.98 | 0.70 [0.57, 0.86] · 0.96 | 0.82 [0.76, 0.88] · 0.75 | 0.56 [0.47, 0.67] · 1.03 | 0.48 [0.42, 0.55] · 1.32 |
| BA(250, 6) | 0.52 [0.43, 0.64] · 0.99 | 0.53 [0.42, 0.66] · 1.04 | 0.69 [0.55, 0.82] · 0.83 | 0.35 [0.28, 0.46] · 0.94 | 0.26 [0.20, 0.38] · 1.18 |
| G(125, 0.1) | 0.71 [0.66, 0.75] · 0.98 | 0.72 [0.66, 0.78] · 0.97 | 0.88 [0.82, 0.94] · 1.17 | 0.61 [0.56, 0.66] · 1.09 | 0.50 [0.45, 0.54] · 0.91 |
| BA(200, 8) | 0.72 [0.67, 0.77] · 1.00 | 0.68 [0.62, 0.74] · 0.95 | 0.85 [0.78, 0.93] · 0.94 | 0.41 [0.38, 0.45] · 1.14 | 0.33 [0.30, 0.36] · 1.15 |
| G(150, 0.083) | 0.88 [0.80, 0.98] · 1.03 | 0.88 [0.78, 0.98] · 1.00 | 0.87 [0.78, 0.97] · 0.95 | 0.62 [0.58, 0.66] · 0.82 | 0.61 [0.54, 0.69] · 0.83 |
| BA(250, 8) | 0.92 [0.83, 1.02] · 1.04 | 0.84 [0.76, 0.92] · 0.96 | 0.96 [0.87, 1.07] · 1.03 | 0.44 [0.40, 0.49] · 0.85 | 0.39 [0.35, 0.44] · 0.79 |
| BA(300, 8) | 0.93 [0.85, 1.03] · 1.05 | 0.96 [0.87, 1.06] · 1.03 | 1.04 [0.92, 1.20] · 1.09 | 0.48 [0.44, 0.53] · 0.86 | 0.44 [0.39, 0.50] · 0.82 |

**Without Gomory cuts, both rules are faster on small and sparse graphs, with the same trees.** The learned rule gains the most (0.40 to 0.72 of its time on the five smaller or sparser sets), `relpscost` less (0.69 to 0.88), since strong branching takes 40 to 62% of its time there. The trees and the root bounds barely change: in these settings, Gomory cuts cost much and bring little. The time saved exceeds the time of the separator itself: on G(125, 0.1), with the learned rule, Gomory took 0.15 s and the solving time falls by 0.60 s, of which 0.19 s in the heuristics, 0.12 s in the aggregation separator and the cut pool, and 0.08 s in the node LPs; a likely reason, not checked, is that Gomory cuts are dense rows that make every LP of the solve slower, diving LPs included. The gain shrinks with the size and is not significant on BA(250, 8) and BA(300, 8), for both rules. Removing distribution diving saves 4 to 9% on the smaller sets with the learned rule, nothing beyond, and adds little to the removal of Gomory cuts.

**At equal settings, the learned rule keeps or widens its lead:** without Gomory cuts and distribution diving for both rules, it takes 0.26 to 0.61 of the time of `relpscost`, against 0.35 to 0.62 with Gomory cuts. The learned rule, without both, takes 0.18 to 0.54 of the time of `oddcycle`, lifted, with `relpscost`, the previous best configuration of SCIP.

The two sessions are 40 minutes apart; the settings were chosen on the test instances, like the earlier ones; the validation instances below confirm them.

### On the validation instances

Every setting of the last sections (lifting, `oddcycle`, Gomory cuts off) was chosen on the test instances. `EXPERIMENT=validation` runs them again on instances never used for a choice: the validation instances of the training sizes (seeds 61 to 80) and, for the other sets, ten new instances of seeds 61 to 70 (`mis-generator batch`, in `data/instances/validation/`), with `oddcycle`, lifted, lifted without Gomory cuts, each with `relpscost` and with the learned rule (`learned_oddcycle` is new), in one session, interleaved on each instance, SCIP seed 0, time limit 3,600 s. All 600 runs are solved.

Ratio of the times (unshifted, 95% bootstrap interval) · nodes (shifted by 100); "learned, tuned" is the learned rule with `oddcycle`, lifted, without Gomory cuts:

| Set | `relpscost`, lifted / not lifted | learned, lifted / not lifted | learned, without Gomory / with | learned / `relpscost`, both without Gomory | learned, tuned / `relpscost` with `oddcycle`, lifted |
|---|---|---|---|---|---|
| G(125, 0.1) | 0.91 [0.85, 0.97] · 0.70 | 0.79 [0.72, 0.85] · 0.72 | 0.84 [0.76, 0.93] · 1.26 | 0.50 [0.42, 0.59] · 1.10 | 0.44 [0.37, 0.52] · 1.15 |
| BA(200, 8) | 0.76 [0.70, 0.81] · 0.69 | 0.76 [0.72, 0.82] · 0.86 | 0.69 [0.60, 0.77] · 0.98 | 0.29 [0.26, 0.33] · 1.05 | 0.28 [0.24, 0.32] · 1.24 |
| G(150, 0.054) | 0.95 [0.89, 1.01] · 0.89 | 0.93 [0.85, 1.01] · 0.82 | 0.66 [0.53, 0.79] · 1.09 | 0.38 [0.30, 0.47] · 1.14 | 0.33 [0.25, 0.41] · 1.14 |
| BA(250, 6) | 0.83 [0.72, 0.94] · 0.89 | 0.86 [0.75, 0.98] · 0.81 | 0.54 [0.43, 0.65] · 1.01 | 0.27 [0.24, 0.34] · 1.01 | 0.22 [0.18, 0.27] · 0.99 |
| G(150, 0.083) | 0.84 [0.73, 0.95] · 0.77 | 0.75 [0.67, 0.83] · 0.82 | 0.86 [0.81, 0.90] · 0.95 | 0.55 [0.51, 0.60] · 0.83 | 0.52 [0.48, 0.56] · 0.85 |
| BA(250, 8) | 0.80 [0.74, 0.87] · 0.79 | 0.77 [0.72, 0.83] · 0.81 | 0.78 [0.67, 0.89] · 1.00 | 0.34 [0.29, 0.40] · 0.90 | 0.34 [0.27, 0.42] · 1.00 |
| BA(300, 8) | 0.88 [0.77, 1.02] · 0.87 | 0.80 [0.70, 0.91] · 1.02 | 0.95 [0.85, 1.06] · 0.98 | 0.49 [0.40, 0.62] · 0.85 | 0.45 [0.35, 0.64] · 0.82 |
| G(200, 0.0625) | 0.90 [0.81, 0.99] · 0.99 | 0.78 [0.71, 0.87] · 0.84 | 1.04 [0.98, 1.12] · 1.07 | 0.74 [0.66, 0.83] · 0.83 | 0.61 [0.55, 0.69] · 0.69 |

**The choices hold on fresh instances.** Lifting speeds up both rules on every set (0.75 to 0.95 of the time, significant on 13 of 16 pairs). Without Gomory cuts, the learned rule is faster on six sets of eight (0.54 to 0.86), and no slower on BA(300, 8) and G(200, 0.0625), where the test showed no gain either; the trees change more than on the test (26% more nodes on G(125, 0.1), still 16% less time). At equal settings, the learned rule takes 0.27 to 0.74 of the time of `relpscost`; tuned, it takes 0.22 to 0.61 of the time of the best configuration of SCIP, with a lead that shrinks with the size as on the test. The selection on the test instances did not inflate the gains.

### Headroom of imitation in the deployed settings

[How far imitation can go](#how-far-imitation-can-go) measured the expert in the study settings. In the deployed settings (`oddcycle`, lifted, without Gomory cuts), `EXPERIMENT=headroom` runs the expert with and without its pruning against the learned rule (configurations `fullstrong_oddcycle_cliquelifting_nogomory`, `fullstrong_nocutoff_oddcycle_cliquelifting_nogomory`), on the test instances, SCIP seed 0. All 210 runs are solved; only the nodes count here (the expert takes 40 to 120 s per instance).

| Test set, nodes (shifted geometric mean) | learned | expert | expert without pruning | without pruning / learned |
|---|---|---|---|---|
| G(125, 0.1) | 735 | 430 | 649 | 0.90 [0.82, 0.98] |
| BA(200, 8) | 241 | 168 | 244 | 1.01 [0.91, 1.12] |
| G(150, 0.054) | 401 | 231 | 343 | 0.88 [0.76, 1.05] |
| G(150, 0.083) | 2,249 | 1,280 | 1,998 | 0.89 [0.77, 1.04] |
| BA(250, 8) | 710 | 407 | 582 | 0.84 [0.77, 0.91] |

**A better imitation would gain little here.** The expert without its pruning, the tree of a perfect imitation, has 0 to 16% fewer nodes than the learned rule, against 42% on Erdős–Rényi in the study settings: the cuts at the nodes and the lifted formulation shrink what separates the two rules. Retraining the model in the deployed settings, which needs a new collection, would gain at most about 10% of the nodes, less in time. The expert's lead now lies in its pruning (25 to 40% of the nodes), which only strong branching can recover.

### Strong branching on the model's first candidates, in the deployed settings

[Strong branching on the model's first candidates](#strong-branching-on-the-models-first-candidates) did not pay in the study settings. In the deployed settings, where the expert's lead lies in its pruning, `EXPERIMENT=strong_branching` tries it again: the learned rule with strong branching on its first K = 1 and K = 2 candidates (`learned_sb1_…`, `learned_sb2_oddcycle_cliquelifting_nogomory`; `run_ablation.sh` takes K as the sixth field of a configuration), against the learned rule alone and `relpscost`, all with `oddcycle`, lifted, without Gomory cuts, in one session, interleaved on each instance, test instances, SCIP seed 0. All 400 runs are solved.

Ratio of the times (unshifted, 95% bootstrap interval) · nodes (shifted by 100):

| Set | K = 1 / learned | K = 2 / learned | K = 1 / `relpscost` | learned / `relpscost` |
|---|---|---|---|---|
| G(150, 0.040) | 1.22 [1.11, 1.34] · 0.91 | 1.52 [1.42, 1.66] · 0.94 | 0.36 [0.31, 0.41] · 1.13 | 0.29 [0.25, 0.35] · 1.24 |
| G(150, 0.054) | 1.32 [1.15, 1.49] · 0.83 | 1.65 [1.41, 1.90] · 0.77 | 0.62 [0.49, 0.73] · 1.11 | 0.47 [0.42, 0.53] · 1.35 |
| BA(250, 6) | 1.38 [1.24, 1.57] · 0.94 | 1.54 [1.31, 1.86] · 0.88 | 0.36 [0.28, 0.50] · 1.06 | 0.26 [0.20, 0.38] · 1.13 |
| G(125, 0.1) | 1.28 [1.23, 1.35] · 0.73 | 1.58 [1.45, 1.71] · 0.65 | 0.62 [0.57, 0.68] · 0.67 | 0.48 [0.45, 0.52] · 0.91 |
| BA(200, 8) | 1.39 [1.23, 1.58] · 0.85 | 1.55 [1.40, 1.71] · 0.71 | 0.48 [0.44, 0.53] · 1.03 | 0.35 [0.32, 0.38] · 1.22 |
| G(150, 0.083) | 1.37 [1.24, 1.54] · 0.71 | 1.69 [1.55, 1.86] · 0.60 | 0.86 [0.75, 0.97] · 0.63 | 0.63 [0.56, 0.71] · 0.89 |
| BA(250, 8) | 1.50 [1.37, 1.63] · 0.76 | 1.97 [1.69, 2.25] · 0.66 | 0.64 [0.54, 0.75] · 0.65 | 0.42 [0.37, 0.49] · 0.86 |
| BA(300, 8) | 1.65 [1.49, 1.85] · 0.73 | 2.34 [2.08, 2.64] · 0.68 | 0.70 [0.63, 0.79] · 0.61 | 0.43 [0.39, 0.47] · 0.84 |

**Strong branching recovers the expert's pruning, but costs more than it saves.** With K = 2, the trees come down to those of the expert (shifted geometric means of 443, 141, 1,321 and 433 nodes on G(125, 0.1), BA(200, 8), G(150, 0.083) and BA(250, 8), against 430, 168, 1,280 and 407 for the expert in the [headroom](#headroom-of-imitation-in-the-deployed-settings) runs), yet the time rises by 1.5 to 2.3 times; with K = 1, the trees are 6 to 29% smaller and the time 1.2 to 1.7 times longer, the more so on the larger sets. The learned rule alone stays the fastest configuration everywhere, as in the study settings. With the expert's tree within reach of an imitation (0 to 16% of the nodes) and its pruning too dear, the branching decisions are no longer what limits the solving time in these settings: the node LPs are.

## Final run

The configurations of the last sections come from sessions weeks apart. `EXPERIMENT=final` runs the ten main ones again in one session, interleaved on each instance, on the nine test sets (the six sets and the three sparse points of the density sweep), SCIP seed 0, time limit 3,600 s, with SCIP's statistics; all 1,100 runs are solved, in 9.6 hours.

Ratio of the times to SCIP as shipped (`default`, unshifted geometric mean of the per-instance ratios):

| Set | `study` | `no_node_gomory` | `oddcycle` | learned, `study` | learned, `no_node_gomory` | `oddcycle`, lifted | `oddcycle`, lifted, without Gomory | learned, `oddcycle`, lifted | learned, `oddcycle`, lifted, without Gomory |
|---|---|---|---|---|---|---|---|---|---|
| G(150, 0.040) | 0.90 | 0.92 | 1.05 | 0.49 | 0.50 | 0.98 | 0.71 | 0.52 | 0.20 |
| G(150, 0.054) | 0.43 | 0.43 | 0.47 | 0.24 | 0.23 | 0.43 | 0.35 | 0.24 | 0.16 |
| BA(250, 6) | 0.74 | 0.75 | 0.84 | 0.32 | 0.33 | 0.76 | 0.52 | 0.26 | 0.14 |
| G(125, 0.1) | 0.40 | 0.38 | 0.40 | 0.25 | 0.23 | 0.36 | 0.32 | 0.22 | 0.15 |
| BA(200, 8) | 0.61 | 0.60 | 0.65 | 0.27 | 0.27 | 0.54 | 0.46 | 0.22 | 0.16 |
| G(150, 0.083) | 0.45 | 0.39 | 0.43 | 0.30 | 0.24 | 0.35 | 0.30 | 0.22 | 0.19 |
| BA(250, 8) | 0.62 | 0.61 | 0.54 | 0.35 | 0.28 | 0.44 | 0.42 | 0.20 | 0.18 |
| G(200, 0.0625) | 1.03 | 0.61 | 0.57 | 0.87 | 0.46 | 0.45 | 0.45 | 0.31 | 0.30 |
| BA(300, 8) | 0.91 | 0.70 | 0.62 | 0.68 | 0.43 | 0.48 | 0.50 | 0.23 | 0.21 |

The learned rule with `oddcycle`, lifted, without Gomory cuts, against three references (95% bootstrap interval):

| Set | / `default` | / `oddcycle`, lifted (`relpscost`) | / `relpscost`, same settings | learned / `relpscost`, study settings |
|---|---|---|---|---|
| G(150, 0.040) | 0.20 [0.18, 0.24] | 0.21 [0.18, 0.24] | 0.29 [0.25, 0.35] | 0.54 [0.46, 0.62] |
| G(150, 0.054) | 0.16 [0.15, 0.19] | 0.38 [0.35, 0.43] | 0.47 [0.41, 0.52] | 0.56 [0.47, 0.64] |
| BA(250, 6) | 0.14 [0.10, 0.18] | 0.18 [0.15, 0.22] | 0.26 [0.20, 0.38] | 0.43 [0.36, 0.51] |
| G(125, 0.1) | 0.15 [0.14, 0.17] | 0.43 [0.39, 0.48] | 0.48 [0.45, 0.52] | 0.62 [0.59, 0.66] |
| BA(200, 8) | 0.16 [0.14, 0.18] | 0.29 [0.26, 0.33] | 0.35 [0.32, 0.38] | 0.44 [0.40, 0.48] |
| G(150, 0.083) | 0.19 [0.17, 0.22] | 0.55 [0.50, 0.59] | 0.63 [0.55, 0.71] | 0.67 [0.60, 0.74] |
| BA(250, 8) | 0.18 [0.16, 0.20] | 0.41 [0.34, 0.50] | 0.43 [0.37, 0.50] | 0.57 [0.52, 0.62] |
| G(200, 0.0625) | 0.30 [0.28, 0.32] | 0.67 [0.63, 0.73] | 0.67 [0.61, 0.73] | 0.85 [0.79, 0.90] |
| BA(300, 8) | 0.21 [0.19, 0.25] | 0.44 [0.39, 0.51] | 0.43 [0.39, 0.47] | 0.74 [0.62, 0.89] |

**The final configuration takes 0.14 to 0.30 of the time of SCIP as shipped, and 0.18 to 0.67 of the time of the best configuration of SCIP**, on every set. Its lead over `relpscost` at equal settings shrinks with the size much less than in the study settings (0.67 against 0.85 at G(200, 0.0625), 0.43 against 0.74 at BA(300, 8)): the learned branching and the cuts at the nodes complement each other.

**The earlier sessions stand.** Against the same configurations in their earlier sessions, the trees are identical on every instance (ratio of nodes 1.00), the times of SCIP's configurations within 3% (16% faster for `default` on G(125, 0.1)), and those of the learned configurations 5 to 9% faster, which is the gain of the faster features and inference ([Cheaper features and inference](#cheaper-features-and-inference)), made in between.

### Larger sizes

**Beyond the largest test sets, the final configuration keeps a clear lead over `relpscost`, eroding slowly on Erdős–Rényi graphs.** At equal settings, the learned rule takes 0.49 of the time of `relpscost` on BA(400, 8) (0.43 on BA(300, 8)) and 0.77 on G(250, 0.05) (0.67 on G(200, 0.0625)).

`EXPERIMENT=larger` runs the pair on three larger sets of `mis-generator` (seeds 81 to 90, `data/instances/generalization/`):
- G(250, 0.05), which keeps the mean degree of G(125, 0.1);
- BA(400, 8) and BA(500, 8), which keep the k of BA(200, 8).

SCIP seed 0, time limit 3,600 s, tables in `experiments/cuts/results/larger/`. Shifted means over the instances solved by both rules, and ratio of the learned rule to `relpscost` (time with 95% interval · nodes):

| Set | Instances solved by both | `relpscost` | learned | learned / `relpscost` |
|---|---|---|---|---|
| G(250, 0.05) | 9 of 9 | 404,916 · 1,541.9 s | 334,062 · 1,180.9 s | 0.77 [0.72, 0.82] · 0.83 |
| BA(400, 8) | 10 of 10 | 15,650 · 361.9 s | 11,090 · 179.1 s | 0.49 [0.40, 0.62] · 0.71 |
| BA(500, 8) | 2 of 3 | 59,249 · 1,995.6 s | 43,616 · 1,224.8 s | 0.61 (0.47 and 0.81) · 0.74 |

- **G(250, 0.05):** the learned rule is faster on all nine instances (0.67 to 0.88 of the time). A node costs about as much with either rule (3.4 against 3.6 ms), so the gain comes from the smaller trees.
- **BA(400, 8):** the per-instance ratios spread from 0.27 to 0.92. A node is cheaper with the learned rule (14.6 against 19.4 ms), since `relpscost` still pays for its strong branching on trees of this size.
- **BA(500, 8):** a single pair takes 40 min to 2 h. One instance (seed 82) reaches the limit with both rules. The learned rule ends it with the better dual bound (173.1 against 177.3, best solution 165).

## Primal heuristics

In the deployed settings, the primal heuristics take 8 to 19% of the time with the learned rule on all sets but G(200, 0.0625) (3 to 9% with `relpscost`), spread over a dozen of them, while the incumbents come mostly from integral LP solutions, strong branching and the trivial and clique heuristics before the root LP (SCIP's statistics of the [final run](#final-run)). Learning when to run which heuristic (Khalil et al. 2017, Chmiela et al. 2021) can gain at most what an oracle gains: `EXPERIMENT=heuristics` runs, for both rules, the deployed settings, the same without primal heuristics (`oddcycle_cliquelifting_nogomory_noheur.set`: SCIP's "heuristics emphasis off", but the trivial and clique heuristics and `trysol`), and the same starting from an optimal solution (`mis-benchmark --primal-oracle on`: a first solve with the same settings, not measured, gives the solution, which the measured run gets as its first incumbent). Test instances, one session, interleaved on each instance, SCIP seed 0; all 600 runs are solved.

Ratio of the times (unshifted, 95% bootstrap interval) · nodes (shifted by 100):

| Set | learned: without heuristics / deployed | learned: oracle / without heuristics | learned: oracle / deployed | `relpscost`: without heuristics / deployed | `relpscost`: oracle / deployed |
|---|---|---|---|---|---|
| G(150, 0.040) | 0.87 [0.80, 0.94] · 1.15 | 0.81 [0.74, 0.89] · 0.88 | 0.70 [0.66, 0.75] · 1.02 | 1.13 [1.01, 1.31] · 1.00 | 0.69 [0.47, 0.91] · 0.83 |
| G(150, 0.054) | 0.84 [0.78, 0.92] · 1.00 | 0.87 [0.74, 1.00] · 0.96 | 0.73 [0.62, 0.82] · 0.96 | 1.09 [1.00, 1.21] · 1.44 | 0.96 [0.83, 1.06] · 0.84 |
| BA(250, 6) | 1.03 [0.87, 1.23] · 1.26 | 0.66 [0.59, 0.73] · 0.82 | 0.67 [0.59, 0.77] · 1.04 | 0.96 [0.93, 0.99] · 1.01 | 0.79 [0.69, 0.90] · 0.79 |
| G(125, 0.1) | 0.90 [0.82, 1.00] · 1.11 | 0.89 [0.80, 0.99] · 0.89 | 0.80 [0.74, 0.87] · 0.98 | 0.90 [0.84, 0.96] · 0.97 | 0.88 [0.82, 0.94] · 0.65 |
| BA(200, 8) | 0.87 [0.80, 0.95] · 1.13 | 0.80 [0.72, 0.88] · 0.82 | 0.70 [0.64, 0.76] · 0.92 | 0.95 [0.91, 0.99] · 1.05 | 0.93 [0.87, 0.98] · 0.77 |
| G(150, 0.083) | 0.86 [0.77, 0.96] · 1.05 | 0.97 [0.88, 1.07] · 0.89 | 0.83 [0.74, 0.94] · 0.93 | 0.97 [0.86, 1.08] · 1.11 | 0.83 [0.72, 0.92] · 0.76 |
| BA(250, 8) | 1.00 [0.89, 1.13] · 1.32 | 0.81 [0.67, 0.96] · 0.68 | 0.81 [0.72, 0.91] · 0.89 | 0.97 [0.88, 1.08] · 1.02 | 0.91 [0.80, 1.04] · 0.80 |
| BA(300, 8) | 1.20 [0.99, 1.46] · 1.19 | 0.68 [0.54, 0.86] · 0.69 | 0.82 [0.71, 0.94] · 0.82 | 0.96 [0.82, 1.09] · 0.98 | 0.89 [0.81, 0.97] · 0.82 |

**The heuristics pay on some sets and cost on others, and no fixed choice gets close to the oracle.** Without heuristics, the learned rule is faster on the Erdős–Rényi sets and on BA(200, 8) (0.84 to 0.90 of the time), but its trees grow (5 to 32% more nodes) and it is no faster on BA(250, 6) and BA(250, 8), slower on BA(300, 8) (1.20, interval reaching 0.99): there, the heuristics find the optimum earlier than the LP solutions would. With `relpscost`, removing them changes little (0.90 to 1.13). The oracle bounds what any policy could gain: 0.67 to 0.83 of the time of the deployed settings with the learned rule, 0.69 to 0.96 with `relpscost`. Against the better of the two fixed choices on each set, 3 to 33% of the time is left (the most on the Barabási–Albert sets, where the heuristics both cost and help) to a policy that would find the optimum at once and never spend a heuristic call after it; a learned policy would recover part of that at best, since it has to find the solution, and the oracle also spares the learned rule the noise of an incumbent that changes during the search.

This is more room than for the separators (1 to 7% for an oracle over five fixed configurations), and the only lever left of that size in these settings, but a modest one: the branching decisions are within 0 to 16% of the nodes of a perfect imitation, and the remaining time goes to the node LPs.


## Setting of Gasse et al. (2019)

Gasse et al. test their learned rules on maximum independent set with Barabási–Albert graphs of affinity 4 (the paper says Erdős–Rényi; their code builds Barabási–Albert graphs). They train on 500 vertices and test on 500 (Easy), 1,000 (Medium) and 1,500 (Hard), in SCIP 6.0.1 with cuts at the root only, no restarts and a 1 h limit, which are the study settings here. On this problem none of their learned rules is faster than `relpscost` beyond the training size. Their bipartite model takes 6.43 s against 8.77 s at 500 vertices, 192.91 s against 110.99 s at 1,000 (1.74 times slower, 82 of 100 runs solved), and 2,024 s against 2,046 s at 1,500.

**In that setting, on their own instances, the perceptron trained on BA(200, 8) takes 0.46 of the time of `relpscost` at 1,000 vertices.** On graphs of the same size and affinity from our generator, it takes 0.35 in the study settings and 0.29 in the deployed settings, and 0.28 at 1,500 vertices. It was not retrained: the model is `mlp32_ba1`. Their figures come from another SCIP version and another machine, so the comparison with them holds only in ratios.

### On their instances

`experiments/gasse/generate_instances.py` runs their generator (`01_generate_instances.py` of their repository) for BA(1000, 4), seeds 81 to 90. It writes each graph three ways: their clique formulation, one constraint per edge, and the `.mis` file of `mis-benchmark`. `experiments/gasse/run_formulations.sh` then solves each instance four times, in their settings:

- both LP files with the `scip` binary;
- `relpscost` and the learned rule with `mis-benchmark`, study settings.

All 40 runs are solved; the table is `experiments/cuts/results/gasse_lp/runs.csv`. Means are shifted by 1, as in their paper:

| Run | Time | Nodes | First LP bound | Root bound |
|---|---|---|---|---|
| clique formulation, `scip` | 67.5 s | 2,074 | 491.3 | 468.6 |
| edge formulation, `scip` | 64.1 s | 1,844 | 500.0 | 468.4 |
| `relpscost`, `mis-benchmark` | 64.5 s | 1,844 | 500.0 | 468.4 |
| learned rule, `mis-benchmark` | 29.9 s | 1,057 | 500.0 | 468.8 |

- **The formulation makes no difference.** Clique against edge formulation: 1.06 [0.86, 1.25] of the time, 1.08 [0.84, 1.35] of the nodes. On these sparse graphs the greedy partition finds few cliques beyond the edges (3,940 constraints for 3,984 edges on seed 81), and the root cuts close the gap in the first LP bound.
- **Both tools agree.** `mis-benchmark` with `relpscost` explores the same tree as the `scip` binary on the edge formulation, on all ten instances.
- **The learned rule** takes 0.46 [0.39, 0.53] of the time of `relpscost` and 0.60 [0.46, 0.76] of its nodes; against their formulation, 0.44 [0.35, 0.57] of the time.

**Node counts are not comparable with theirs.** They report 729 nodes for `relpscost` at this size, against 1,844 here, but their node column averages only the instances solved by every rule. Full strong branching solves 74 of their 100 runs, so the hardest instances are left out. The trees vary widely from one instance to the next (124 to 9,470 nodes for `relpscost`), so ten instances do not settle what remains of the difference, nor whether SCIP 6.0.1 accounts for part of it.

### On graphs of our generator

`EXPERIMENT=gasse` of `experiments/cuts/run_ablation.sh` runs on BA(500, 4) and BA(1000, 4) (seeds 81 to 90, from `mis-generator`) with six configurations:

- study settings and SCIP's default settings, with `relpscost`;
- `relpscost` and the learned rule with the study settings, lifted;
- `relpscost` and the learned rule in the deployed settings (`oddcycle`, lifted, without Gomory cuts).

On BA(1500, 4) it runs only the deployed pair: on a first instance, every configuration with the study settings or SCIP's default settings reached a 600 s limit (`experiments/cuts/results/gasse_calibration/`). SCIP seed 0, all 140 runs solved, tables in `experiments/cuts/results/gasse/`. Nodes · time for `relpscost`, then the ratio of the learned rule to it (time with 95% interval · nodes):

| Set | `relpscost`, study, lifted | learned / `relpscost`, study, lifted | `relpscost`, deployed | learned / `relpscost`, deployed |
|---|---|---|---|---|
| BA(500, 4) | 48 · 4.5 s | 0.63 [0.49, 0.81] · 1.05 | 3 · 1.2 s | 0.63 [0.42, 0.90] · 1.10 |
| BA(1000, 4) | 7,629 · 149.6 s | 0.35 [0.28, 0.43] · 0.38 | 322 · 38.5 s | 0.29 [0.25, 0.35] · 0.54 |
| BA(1500, 4) | | | 940 · 280.2 s | 0.28 [0.24, 0.32] · 0.48 |

- **At 500 vertices there is little to learn.** In the deployed settings, SCIP solves the instances in 3 nodes and about a second.
- **At 1,000 and 1,500 vertices the lead of the learned rule is the largest measured on maximum independent set**, although the model was trained on smaller and denser graphs. The deployed configuration takes 0.08 of the time of SCIP with its default settings at 1,000 vertices.
- **The lifting does not help the study settings on these graphs** (1.06 [0.78, 1.43] of the time at 1,000 vertices). The first LP bound only drops from 500 to 476, against a quarter on the denser sets of [Clique formulation](#clique-formulation).
- **Our generator gives harder instances on these seeds** than theirs: 6,929 nodes for `relpscost` in the study settings against 2,049 on their instances (both shifted by 100). Given the spread between instances, ten seeds do not show whether the two generators differ.

### Headroom of imitation at 1,000 vertices

`EXPERIMENT=gasse_headroom` runs the expert, with and without its pruning, against the learned rule in the deployed settings, on the first three instances of BA(1000, 4). The expert takes 15 to 48 min per instance.

| Instance | learned | expert | expert without pruning |
|---|---|---|---|
| seed 81 | 128 | 63 | 79 |
| seed 82 | 115 | 43 | 59 |
| seed 83 | 27 | 22 | 24 |

A perfect imitation would explore about 17% fewer nodes (shift 100; 34% unshifted). That is more than at the training sizes (0 to 16%, [Headroom of imitation in the deployed settings](#headroom-of-imitation-in-the-deployed-settings)), but on trees of about a hundred nodes that the learned rule solves in 4 to 13 s. Collecting samples at this size would take about 40 min of expert time per instance.

## Job-shop pilot

`experiments/jssp/pilot/jssp_pilot.py` generates Taillard-style instances, writes them as MILPs and solves them with the `scip` binary, SCIP seed 0, four runs at a time (node counts are reliable, times only indicative). Results are in `experiments/jssp/results/`.

**Formulation.** Manne's disjunctive formulation with the makespan of a greedy dispatching rule as big-M and as horizon, and head and tail bounds on the start times. Rectangular instances (10×5, 15×5) are hard for it only because the LP misses the one-machine bound: their optimum equals that bound in 9 cases out of 10, but the root LP reaches 0.47 to 0.62 of it, and SCIP solves 2 of 10 in 300 s. With the bound on the makespan (`bounded`), the root bound is the optimum and the 10×5 instances take 0.7 to 42 s; what is left is finding a schedule, a primal problem. Square instances are where the trees prove optimality: the one-machine bound is 0.80 to 0.84 of the optimum. The time-indexed formulation already takes 15 s of presolving at 4×4.

**Branching rules** (`bounded`, no restarts, 20 instances 10×10, time limit 900 s; shifted geometric means of nodes):

| Rule | Solved | Nodes | Seconds |
|---|---|---|---|
| `relpscost` (SCIP's default) | 20 | 9,583 | 41 |
| full strong branching (`fullstrong`) | 19 | 648 | 99 |
| its choices only (`vanillafullstrong`) | 15 | ≥ 3,721 | 213 |

`vanillafullstrong` makes the choices of full strong branching; it was taken here as the tree that a perfect imitation of the expert's choices could reach. In its default setting, used in this pilot and the next ones, `idempotent = FALSE` still lets strong branching change the problem and its statistics. The collection expert works with `idempotent = TRUE`, which gives larger trees (see [Combinatorial auctions](#combinatorial-auctions)), so the margins of the pilots are optimistic. On the 15 instances all three rules solve, it explores 0.48 of the nodes of `relpscost` (geometric mean of the per-instance ratios), about the margin of the expert without pruning on G(125, 0.1), but with a wide spread: fewer nodes on 9 of the 15 instances only. The five instances it does not solve are the hardest, where it seems furthest ahead. On 8×8 instances, it explores more nodes than `relpscost` (1,138 against 470 on 5 instances). **Full strong branching explores 15 times fewer nodes than `relpscost`, but mostly through its side effects**, which no imitation of its choices recovers; strong branching on the first candidates of a learned rule can recover part of them.

**A primal oracle.** The 20 instances are solved again from their optimal solution, given as the first incumbent (`--oracle`). `relpscost` then explores 1,843 nodes instead of 9,583, in 12.1 s instead of 40.8 s. With the optimum known, `vanillafullstrong` and `relpscost` make trees of the same size (906 and 855 nodes on the 16 instances solved by all rules, a per-instance ratio of 1.02): the lead of the expert's choices came from finding good schedules sooner, not from smaller proofs. Full strong branching keeps its side effects, 48 nodes. In its statistics, it is called 9 times per branched node on average (15 with the oracle): each time a child is infeasible, it fixes the variable, solves the LP again and starts over. It fixes 27 to 42 of the 450 order variables per node, against 0.1 for `relpscost`.

**A tabu search start.** A tabu search with the N5 neighbourhood of Nowicki and Smutnicki (1996), in Python, 10 s per instance (`experiments/jssp/pilot/jssp_tabu.py`), finds the optimum of 14 of the 20 instances and is within 0.2 to 0.9% on five more (3% on the last). Started from its schedules, SCIP does almost as well as from the optimum:

| Start | `relpscost` nodes | seconds | `fullstrong` nodes | seconds |
|---|---|---|---|---|
| none | 9,583 | 40.8 | 559 | 87.9 |
| tabu search | 1,960 | 13.4 | 129 | 18.4 |
| optimum | 1,843 | 12.1 | 112 | 13.6 |

(19 instances for `fullstrong`.) The primal side of the job shop at this size is covered by a classical heuristic.

**Integer times and machine constraints.** Two changes to the model, from the tabu search start (`experiments/jssp/results/pilot10_disjunctive`). In `boundedint`, start times and makespan are integer variables, so SCIP knows that the objective is integral and that a new solution must improve by at least 1; branching stays on the order variables (`branching/preferbinary`). `disjunctive` adds one `cumulative` constraint of capacity 1 per machine on the start times. It only propagates (no cuts): from the time windows of all the operations of a machine together, it deduces orders that the big-M rows, which only see pairs, miss. `disjunctive_ef` turns on SCIP's edge finding as well. The LP is the same in all three.

| Model | Rule | Solved | Nodes | Seconds |
|---|---|---|---|---|
| `bounded` | `relpscost` | 20 | 1,601 | 11.9 |
| `bounded` | `fullstrong` | 19 | 129 | 18.4 |
| `boundedint` | `relpscost` | 20 | 362 | 2.7 |
| `boundedint` | `fullstrong` | 19 | 131 | 5.1 |
| `disjunctive` | `relpscost` | 20 | 16 | 3.7 |
| `disjunctive` | `fullstrong` | 20 | 10 | 3.9 |
| `disjunctive_ef` | `relpscost` | 20 | 21 | 4.2 |

(Means over the 19 instances solved by all.) Integer times alone divide the time by 5. With the machine constraints, 11 instances are solved at the root and the longest takes 19 s instead of 54 s; on the easy ones, the propagation costs about a second. Full strong branching gains nothing more: the propagation finds the fixings it found. Edge finding adds nothing to the time-table edge finding that `cumulative` uses by default.

**15×15.** 20 instances, the `disjunctive` model, a 30 s tabu search start, 900 s (`experiments/jssp/results/pilot15_*`). The gap is measured from the dual bound to the best solution found by any rule:

| Rule | Solved | Mean gap | Nodes in 900 s |
|---|---|---|---|
| `relpscost` | 5 | 11.2% | 25,000 to 50,000 |
| `fullstrong` | 2 | 11.9% | 550 to 1,060 |
| `vanillafullstrong` | 1 | 12.8% | 380 to 1,460 |

On the 15 instances no rule solves, the gaps are about equal (full strong branching and its choices alone each have a smaller gap than `relpscost` on 5). The dual bound hardly moves from the root, where it is close to the one-machine bound, and the tabu search is within 0 to 3% of the best solution found. Full strong branching makes trees 5 to 20 times smaller on the solved instances, but at about one node per second it solves fewer.

**Verdict.** On the job shop, what the MILP lacks is not better branching choices. At 10×10, a complete model (integer times, machine constraints) and a tabu search leave trees of about ten nodes. At 15×15, the bound limits the search, and no branching rule raises it; imitating full strong branching does worse than `relpscost`. There is nothing for a learned branching rule to gain, so no data was collected. Limits: SCIP only, Taillard-style random instances, 10×10 and 15×15.

## Covering pilot

After the job shop, two covering problems, with the same test: does imitating full strong branching keep its margin over `relpscost` when the optimum is given first? `experiments/covering/pilot/covering_pilot.py` writes the instances as MILPs and solves them with the `scip` binary in the settings of the study (no restarts, cuts at the root only), SCIP seed 0, four runs at a time, 900 s; `experiments/covering/run_pilot.sh` runs the whole pilot, and the results are in `experiments/covering/results/`.

- **Minimum dominating set**: min $\sum_v x_v$ subject to $x_v + \sum_{u \in N(v)} x_u \ge 1$ for every vertex $v$, on graphs from `mis-generator`. On Barabási–Albert graphs, SCIP solves it at the root. On Erdős–Rényi graphs, G(125, 0.1) gives about 500 nodes with `relpscost`, G(200, 0.05) about 23,000 (2,000 to 120,000); the pilot uses G(150, 0.067), mean degree 10, 760 to 5,100 nodes.
- **Set cover**: the generator of Gasse et al. (2019), after Balas and Ho (1980), 1,000 columns of costs 1 to 100, density 0.05. With 500 or 750 rows, `relpscost` needs fewer than 300 nodes; the pilot uses 1,000 rows, Gasse et al.'s medium size.

20 instances of each. Nodes are on the instances that all three rules solve; the ratio is the geometric mean of the per-instance ratios to `relpscost`:

| Problem | Start | Rule | Solved | Nodes | Seconds | Ratio |
|---|---|---|---|---|---|---|
| dominating set | none | `relpscost` | 20 | 1,375 | 6.4 | 1 |
| | | `fullstrong` | 20 | 272 | 41.5 | 0.19 |
| | | `vanillafullstrong` | 20 | 478 | 61.0 | 0.34 |
| | | `vanillafullstrong`, `idempotent = TRUE` | 20 | 471 | 54.9 | 0.33 |
| | optimum | `relpscost` | 20 | 782 | 5.5 | 1 |
| | | `fullstrong` | 20 | 156 | 24.3 | 0.19 |
| | | `vanillafullstrong` | 20 | 267 | 35.0 | 0.35 |
| | | `vanillafullstrong`, `idempotent = TRUE` | 20 | 402 | 45.0 | 0.56 |
| set cover | none | `relpscost` | 20 | 536 | 27.3 | 1 |
| | | `fullstrong` | 11 | 74 | 118.6 | 0.13 |
| | | `vanillafullstrong` | 8 | 151 | 171.7 | 0.28 |
| | | `vanillafullstrong`, `idempotent = TRUE` | 7 | 217 | 235.9 | 0.58 |
| | optimum | `relpscost` | 20 | 669 | 27.9 | 1 |
| | | `fullstrong` | 14 | 76 | 122.8 | 0.11 |
| | | `vanillafullstrong` | 9 | 152 | 174.9 | 0.23 |
| | | `vanillafullstrong`, `idempotent = TRUE` | 7 | 200 | 224.0 | 0.53 |

**Dominating set.** The choices of full strong branching alone explore fewer nodes than `relpscost` on all 20 instances (0.17 to 0.78 of them). The optimum given first halves the trees of every rule (`relpscost`: 0.48 of the nodes, per instance), and the margin of the choices stays the same, 0.35. On G(125, 0.1), the margin of the expert without pruning on maximum independent set was about 0.53. The root bound is 0.82 to 0.84 of the optimum.

**Set cover.** `relpscost` solves all 20 instances, 3,095 nodes and 71 s on average; full strong branching makes about one node per second and solves 11, its choices alone 8. The ratios are on these 8 instances (9 with the optimum), the easiest ones: `relpscost` needs 536 nodes on them. The optimum given first hardly changes the trees (0.95 of the nodes of `relpscost`): the search is all in the proof. The margin on the hardest instances is unknown.

**Verdict.** Both problems keep the margin that the job shop lost with the primal oracle: a perfect imitation of the expert's choices would explore about a third of the nodes of `relpscost` on the dominating set and a quarter on set cover. The dominating set is the next problem for the chain: it is posed on the same graphs as maximum independent set, with one variable per vertex. On set cover, each node costs about 20 ms of LP with up to 1,000 candidates, so the features will have to stay cheap.

These margins are optimistic. `vanillafullstrong` ran with its default, `idempotent = FALSE`, which lets strong branching change the problem and its statistics; the collection expert works without these side effects (see [Combinatorial auctions](#combinatorial-auctions)). The rows `idempotent = TRUE` were measured later with the same limits; for set cover, their nodes are on the 7 instances these runs solve, which the other rules solve too. Without side effects and with the optimum given first, the choices of the expert explore 0.56 of the nodes of `relpscost` on the dominating set instead of 0.35, and 0.53 on set cover instead of 0.24 on the same 7 instances. Both problems keep a margin, smaller than the pilot said, and the learned rules beat `relpscost` in time on both. On set cover, half of the runs without side effects reach the limit of 900 s.

**Set cover with 7,200 s.** `experiments/covering/run_pilot_long.sh` runs `relpscost` and the expert's choices without side effects again, from the optimum, with a limit of 7,200 s (`experiments/covering/results/pilot/setcover_long/`). Nodes and seconds are on the 17 instances both rules solve:

| Rule | Solved | Nodes | Seconds | Ratio |
|---|---|---|---|---|
| `relpscost` | 20 | 3,170 | 57.0 | 1 |
| `vanillafullstrong`, `idempotent = TRUE` | 17 | 1,207 | 1,279.1 | 0.44 |

The 7 instances solved in 900 s give the same ratio as before, 0.53, and the 10 harder ones 0.38. Apart from one trivial instance (27 nodes with `relpscost`, 63 for the expert), the per-instance ratio ranges from 0.32 to 0.58. The three instances left at the limit are also the hardest for `relpscost` (25,800 to 71,500 nodes); the expert stopped there after 4,700 to 6,600 nodes, so their ratio is only known to be above 0.07 to 0.26. On set cover of 1,000 rows, a perfect imitation of the expert's choices would explore about 0.44 of the nodes of `relpscost`, a slightly larger margin than on the dominating set (0.56).

## Dominating set

The chain of maximum independent set, run on the minimum dominating set of the same kind of graphs (`--problem dominating`, `experiments/dom_er150/`). Erdős–Rényi graphs G(150, 0.067), the size of the pilot: training seeds 1 to 60, validation 61 to 80, test 81 to 100. Collecting the expert's samples on the training and validation graphs took about half an hour with 4 jobs. The model is that of maximum independent set (the 44 features, a perceptron with two hidden layers of 32, 20 epochs), trained on these samples (`mlp32`). It picks the expert's candidate at 19% of the validation nodes, and that candidate is ranked 5.4th on average. One on-policy round, driven by `mlp32`, adds the samples of the nodes it visits (31,500 decisions, 18% of them the expert's choice), and `mlp32_dagger1` is trained on both sets.

Test set, 20 instances, 3 SCIP seeds, all solved; the experts on seed 0 only. The ratios are the geometric means of the per-instance ratios to `relpscost`:

| Rule | Nodes | Seconds | Node ratio | Time ratio |
|---|---|---|---|---|
| `relpscost` | 2,033 | 5.9 | 1 | 1 |
| `mlp32` | 1,377 | 3.0 | 0.68 | 0.48 |
| `mlp32_dagger1` | 1,315 | 3.0 | 0.65 | 0.47 |
| `misfullstrong_nocutoff` (seed 0) | 1,086 | 66.3 | | |
| `misfullstrong` (seed 0) | 741 | 68.4 | | |

The learned rule is faster than `relpscost` on all 60 runs and explores fewer nodes on 52 of them (55 after the on-policy round). Features and inference take 2.7% of its time. Both gains are larger than on maximum independent set with the same settings: on G(125, 0.1), the perceptron explored 0.69 to 0.74 of the nodes of `relpscost` (ratio of the means) and took 0.68 of its time. The on-policy round removes 4% of the nodes and 1% of the time, within the noise (the standard error of the ratio is about 3%). On maximum independent set, the first round removed 12% of the nodes of the model trained on the expert's samples alone; here that model is already close. On seed 0, the tree a perfect imitation of the expert's choices would explore (`misfullstrong_nocutoff`) has 1.27 times fewer nodes than that of `mlp32` and 1.17 times fewer than that of `mlp32_dagger1` (ratio of the means), against 1.42 on G(125, 0.1).

The rules ran in two sessions (`mlp32`, then `mlp32_dagger1` with `relpscost` again and `mlp32` again): node counts are identical between them, and the times of `relpscost` differ by 1%.


## Set cover

The chain on set cover (`--problem setcover`, `experiments/sc500/`), with the generator of Gasse et al. (2019) used in the covering pilot: 1,000 columns, density 0.05, costs 1 to 100. The training (seeds 1 to 60), validation (61 to 80) and test (81 to 100) instances have 500 rows, the training size of Gasse et al.; instances with 1,000 rows measure the transfer to larger instances without retraining: the 20 of the pilot (seeds 1 to 20) and 30 more (seeds 21 to 50). 30 instances of each size from 400 to 1,000 rows (seeds 101 to 130) trace the curve along the size. The columns take the place of the vertices, in a graph without edges: the features of the graph are constant there, and the covering features ([learning-to-branch.md](learning-to-branch.md#1-features)) describe each column through its rows.

The trees are very uneven at this size (`relpscost` needs from a few nodes to more than 10,000) and the expert makes about one node per second, so each collection stops after 300 nodes or 30 minutes (`experiments/sc500/build_dataset.sh`). 53 of the 60 training trees are complete; the training set has 5,465 samples, 3,428 of them usable, and took about an hour of computing.

### Model selection

On the validation instances, 3 SCIP seeds, all solved (`experiments/sc500/run_model_selection.sh`). The models are perceptrons with two hidden layers of 32, trained on the expert's samples:

| Model | Features | Validation accuracy | Nodes | Seconds | Node ratio | Time ratio |
|---|---|---|---|---|---|---|
| `relpscost` | | | 85 | 5.92 | 1 | 1 |
| `mlp32_graph` | 44: the graph alone | 0.15 | 310 | 4.08 | 6.36 | 0.68 |
| `mlp32` | 58: + covering features | 0.24 | 169 | 3.42 | 3.51 | 0.58 |
| `mlp32_v5` | 67: + estimates of the children | 0.25 | 158 | 3.39 | 3.18 | 0.57 |

The covering features carry the model: without them, the trees are 1.8 times larger (node ratio 0.55 with them, on 55 of the 60 runs) and the solves 15% slower (0.85, on 51). The first-order estimates of the children remove another 9.5% of the nodes (0.905, on 44 of the 60 runs, about five standard errors) but not the time (0.99): at this size most of the time is spent at the root, and the learned rule explores few nodes.

The learning curve is flat, as on maximum independent set: trained on the first 15 and 30 instances, `mlp32` explores 169 and 171 nodes in 3.34 and 3.37 s, the same as on 60, while its validation accuracy rises from 0.21 to 0.24. The learned rule explores two to three times more nodes than `relpscost` on these small trees, where strong branching at the top of the tree pays, and solves in about half the time.

### Test and transfer

Measured once, after the choice of the model on the validation instances (`experiments/sc500/run_test_final.sh`, `run_transfer_v5.sh`). Test: 20 instances with 500 rows, 3 SCIP seeds, the three rules in one session; transfer: the 20 instances of the pilot with 1,000 rows, SCIP seed 0, the two models in one session and `relpscost` in an earlier one. All solved; ratios to `relpscost`:

| Set | Rule | Nodes | Seconds | Node ratio | Time ratio |
|---|---|---|---|---|---|
| test, 500 rows | `relpscost` | 79 | 6.19 | 1 | 1 |
| | `mlp32` | 168 | 3.47 | 3.09 | 0.56 |
| | `mlp32_v5` | 164 | 3.50 | 3.00 | 0.56 |
| transfer, 1,000 rows | `relpscost` | 2,903 | 57.4 | 1 | 1 |
| | `mlp32` | 3,103 | 35.3 | 1.13 | 0.61 |
| | `mlp32_v5` | 2,786 | 33.6 | 1.00 | 0.58 |

Both models are faster than `relpscost` on every run of both sets. On the test instances, the estimates of the children bring less than on the validation ones: `mlp32_v5` against `mlp32`, 0.97 of the nodes (95% interval 0.93 to 1.02) and 1.01 of the time (0.99 to 1.02), so part of the validation gain came from those instances.

On the larger instances, the gain of the estimates was then measured on more runs, to check that it does not come from 20 instances and one SCIP seed: SCIP seeds 1 and 2 on the 20 instances of the pilot, and the 30 new instances with 3 seeds (`experiments/sc500/run_transfer_seeds.sh`, the two models interleaved in one session). With the runs above, 50 instances and 150 pairs of runs, all solved; ratios of `mlp32_v5` to `mlp32`, with 95% intervals over the instances:

| 1,000 rows | Pairs | `mlp32` nodes, seconds | `mlp32_v5` nodes, seconds | Node ratio | Time ratio | Faster on |
|---|---|---|---|---|---|---|
| seeds 1–20, SCIP seed 0 | 20 | 3,103, 35.3 | 2,786, 33.6 | 0.89 (0.85–0.93) | 0.95 (0.92–0.98) | 14 of 20 instances |
| seeds 1–20, SCIP seeds 1, 2 | 40 | 3,034, 33.7 | 2,788, 32.6 | 0.91 (0.87–0.95) | 0.97 (0.95–0.99) | 14 of 20 |
| seeds 21–50, SCIP seeds 0–2 | 90 | 3,901, 40.2 | 3,533, 38.4 | 0.90 (0.87–0.94) | 0.955 (0.93–0.98) | 28 of 30 |
| all | 150 | 3,540, 37.7 | 3,214, 36.1 | 0.90 (0.88–0.93) | 0.96 (0.94–0.98) | 42 of 50 |

The gain holds for each SCIP seed and on the new instances: on these 50 instances, the estimates remove 10% of the nodes, on 46 of them, and 4% of the time. The time gain is smaller because each node costs more: 0.46 ms of features and inference against 0.21 ms. The node ratio does not depend on the size of the tree: it is between 0.89 and 0.93 in each quarter of the runs sorted by tree size (below 1,100 nodes, up to 3,800, up to 7,000, beyond). Nor does it depend on the size of the instances: on fresh instances of every size from 400 to 1,000 rows (next section), it lies between 0.90 and 0.95, and the test instances (0.97) and these 50 (0.90) are two draws on either side. `mlp32` explored the same trees in every session; its times varied by up to 6% between sessions.

### Along the size

`experiments/sc500/run_size_sweep.sh` measures the three rules from 400 to 1,000 rows by steps of 100, 1,000 columns, 30 new instances per size (generation seeds 101 to 130), SCIP seed 0, interleaved on each instance in one session; `experiments/sc500/size_curve.py` computes the means and the 95% bootstrap intervals over the instances, paired for the ratios. All 630 runs are solved. Ratios of the per-instance times and nodes:

| Rows | `relpscost` nodes, seconds | `mlp32` / `relpscost`, time | `mlp32_v5` / `relpscost`, time | `mlp32_v5` / `relpscost`, nodes | `mlp32_v5` / `mlp32`, nodes | `mlp32_v5` / `mlp32`, time |
|---|---|---|---|---|---|---|
| 400 | 34, 3.88 | 0.64 (0.61–0.67) | 0.63 (0.60–0.67) | 4.36 | 0.94 (0.90–1.00) | 0.992 (0.977–1.007) |
| 500 | 137, 7.11 | 0.59 (0.56–0.63) | 0.58 (0.55–0.62) | 2.99 | 0.92 (0.89–0.96) | 0.981 (0.964–0.999) |
| 600 | 254, 10.8 | 0.54 (0.51–0.57) | 0.53 (0.50–0.56) | 1.72 | 0.93 (0.89–0.96) | 0.984 (0.966–1.001) |
| 700 | 384, 14.7 | 0.52 (0.50–0.54) | 0.50 (0.48–0.53) | 1.44 | 0.90 (0.87–0.93) | 0.973 (0.959–0.986) |
| 800 | 684, 22.2 | 0.53 (0.50–0.56) | 0.52 (0.50–0.55) | 1.37 | 0.93 (0.91–0.96) | 0.988 (0.970–1.005) |
| 900 | 1,364, 35.1 | 0.55 (0.51–0.59) | 0.54 (0.50–0.57) | 1.11 | 0.91 (0.88–0.95) | 0.979 (0.956–1.002) |
| 1,000 | 3,078, 59.4 | 0.60 (0.55–0.66) | 0.60 (0.54–0.66) | 1.02 | 0.94 (0.90–0.99) | 0.990 (0.961–1.027) |

Both models are faster than `relpscost` at every size, and most at 600 to 900 rows (0.50 to 0.55 of its time). Their trees catch up with those of `relpscost` as the instances grow, from 4.4 times its nodes at 400 rows to as many at 1,000, but the time ratio rises again past 800 rows: the time per node of `relpscost` falls from 97 ms at 400 rows to 10 ms at 1,000, as its strong branching, done near the top of the tree, spreads over more nodes, while that of the learned rule falls from 22 to 8 ms. The estimates of the children remove 5 to 10% of the nodes at every size, with no trend, and 1 to 3% of the time, significant at 500 and 700 rows only.

### pscost and SCIP's default settings

The two checks of [Two more baselines](#two-more-baselines), on the covering problems (`experiments/covering/run_baselines.sh`): the test instances of the dominating set (`mlp32`) and of set cover (`mlp32_v5`), and the 20 set cover instances of the pilot with 1,000 rows, SCIP seed 0, five configurations interleaved on each instance, all 300 runs solved. Ratios of the per-instance times, with 95% bootstrap intervals, and of the nodes in brackets:

| Set | learned / `pscost`, study | `pscost` / `relpscost`, study | learned / `relpscost`, study | learned / `relpscost`, default | default / study, `relpscost` | default / study, learned |
|---|---|---|---|---|---|---|
| dominating set | 0.58 (0.53–0.63) [0.43] | 0.83 (0.67–1.00) [1.56] | 0.48 (0.40–0.57) [0.66] | 0.41 (0.29–0.58) [0.59] | 3.16 | 2.71 |
| set cover, 500 rows | 0.93 (0.87–1.00) [0.47] | 0.59 (0.56–0.63) [6.10] | 0.55 (0.52–0.59) [2.90] | 0.77 (0.74–0.80) [2.75] | 1.62 | 2.26 |
| set cover, 1,000 rows | 0.66 (0.59–0.73) [0.48] | 0.87 (0.75–1.02) [2.10] | 0.57 (0.53–0.63) [1.01] | 0.74 (0.70–0.78) [1.02] | 1.62 | 2.08 |

The learned rule explores half the nodes of `pscost` on every set and is faster on all 20 instances of the dominating set and of the 1,000-row set cover. On the 500-row set cover, it is only 7% faster (on 15 of the 20 instances): `pscost` alone already takes 0.59 of the time of `relpscost`, with trees six times larger. At the training size of set cover, most of the gain of the learned rule over `relpscost` is thus the strong branching it does not run; its choices count on the dominating set and on the larger set cover instances.

With SCIP's default settings, which separate cuts at the nodes, the learned rule keeps its lead over `relpscost` on every set (0.41 to 0.77 of its time, faster on 59 of the 60 runs). The lead shrinks on set cover (0.55 → 0.77 at 500 rows, 0.57 → 0.74 at 1,000), and at 500 rows the default settings slow the learned rule more than `relpscost` (2.26 against 1.62 times), where it has three times as many nodes on which to separate cuts. The default settings are 1.6 to 3.2 times slower than the study settings for both rules.

### Headroom of imitation and strong branching near the root

How many nodes would a perfect imitation of the expert save? `experiments/sc500/run_headroom.sh` runs the expert with and without its pruning ([Branching in SCIP](learning-to-branch.md#branching-in-scip)) on the 500-row test instances, SCIP seed 0, with the two models and `relpscost`; all 100 runs are solved:

| Test, 500 rows | Nodes | Seconds |
|---|---|---|
| `relpscost` | 83 | 7.37 |
| `mlp32` | 164 | 4.08 |
| `mlp32_v5` | 159 | 4.16 |
| expert (`misfullstrong`) | 78 | 30.2 |
| expert without its pruning (`misfullstrong_nocutoff`) | 126 | 30.2 |

A perfect imitation of the expert's choices would explore 0.80 of the nodes of `mlp32_v5` (95% interval 0.75 to 0.86, fewer on 19 of the 20 instances): a headroom of 20%, as on maximum independent set in the deployed settings ([Headroom of imitation in the deployed settings](#headroom-of-imitation-in-the-deployed-settings)), and at a size where most of the time is spent at the root. The expert's pruning makes 39% of its tree (ratio 0.61). `relpscost` explores fewer nodes than the expert's choices alone on 18 of the 20 instances, and fewer than the expert itself on 13: besides the pruning, its strong branching fixes a variable whenever one of its children is cut off, which the expert does not do.

`experiments/sc500/run_fallback.sh` tries to keep these side effects where they count most: `relpscost` branches at the nodes of depth below D, and `mlp32_v5` below (`mis-benchmark --fallback-depth D`), SCIP seed 0, all runs solved, on the 500-row validation instances and on the 30 instances with 800 rows of the previous section. Ratios to the learned rule alone (D = 0), with 95% intervals for the times:

| D | Validation, 500 rows: time | nodes | 800 rows: time | nodes |
|---|---|---|---|---|
| 1 (root only) | 1.13 (1.08–1.19) | 0.93 | 1.07 (1.05–1.09) | 1.00 |
| 2 | 1.20 (1.13–1.28) | 0.86 | 1.11 (1.08–1.14) | 1.01 |
| 4 | 1.44 (1.37–1.52) | 0.49 | 1.39 (1.33–1.46) | 0.91 |
| 8 | 1.57 (1.48–1.66) | 0.33 | 1.58 (1.50–1.66) | 0.74 |

Every hybrid is slower than the learned rule alone. Strong branching at the root and the first level costs 7 to 20% more time without making the trees significantly smaller; deeper, the trees shrink, towards those of `relpscost` at D = 8, but the strong branching costs more than the nodes it saves. As with strong branching on the model's first candidates on maximum independent set, the learned rule alone remains the fastest.

### The estimates of the children

The estimates (features 58 to 66) are what strong branching measures, at first order: on the 994 usable validation nodes, their per-node rank correlation with the gain strong branching finds is 0.92 for the child at 0 and 0.90 for the child at 1, and their product with the strong branching score 0.73 (0.62 for the pseudo-cost score). Branching on the largest estimated score alone, without learning, picks the expert's candidate at 15.7% of the nodes (pseudo-cost score 10.1%, fractionality 3.3%), with a score ratio of 0.62 (`experiments/sc500/probe_estimates.py`). The perceptron gains less offline (validation accuracy 0.240 → 0.254), since the covering features already hold part of this information.

They cost more than the other features: on the 1,000-row instances, the features take 0.43 ms per node with them and 0.18 ms without, against about 6 ms for the LP of a node. A first version computed every feature for every model and searched the columns made useless through all the rows of every neighbour: 1.15 ms per node, which cancelled the gain in time. The learned rule now computes only the blocks of features its model reads (graph, covering, estimates), with the same values, and the estimates go through the columns positive in the LP only.

### Where the time goes

`experiments/profile/run_covering_profile.sh` records SCIP's statistics of every run on the test instances of the dominating set (G(150, 0.067)), the 500-row set cover and the 1,000-row transfer, SCIP seed 0, with SCIP as shipped, the study settings with `relpscost`, and the study settings with the learned rule (`mlp32` of each problem), interleaved on each instance; `experiments/profile/time_breakdown.py` splits the time ([Where the time goes](#where-the-time-goes)). Mean time per instance, and share of each part in %, mean over the instances (rest: presolve, the rest of the branching rule, propagation, conflict analysis and the time no part accounts for):

| Set | Configuration | Time (s) | LP | SB | separators | ML | heuristics | rest |
|---|---|---|---|---|---|---|---|---|
| dominating set | SCIP default | 26.8 | 18 | 13 | 57 | – | 8 | 4 |
| | study, `relpscost` | 6.8 | 37 | 29 | 6 | – | 20 | 8 |
| | study, learned | 3.8 | 48 | – | 14 | 4 | 27 | 6 |
| set cover, 500 rows | SCIP default | 11.4 | 5 | 12 | 52 | – | 27 | 4 |
| | study, `relpscost` | 7.0 | 8 | 38 | 28 | – | 21 | 5 |
| | study, learned | 3.8 | 17 | – | 48 | 1 | 31 | 4 |
| set cover, 1,000 rows | SCIP default | 161.2 | 18 | 9 | 44 | – | 24 | 6 |
| | study, `relpscost` | 106.5 | 38 | 26 | 5 | – | 24 | 7 |
| | study, learned | 80.3 | 54 | – | 10 | 4 | 26 | 5 |

As on maximum independent set, the separators at the nodes dominate SCIP as shipped (aggregation and Gomory cuts above all), and cutting at the root only already gives 0.31 to 0.62 of its time. The learned rule replaces strong branching, 26 to 38% of the time of `relpscost`, for 1 to 4% in features and inference. Where the gain comes from depends on the set: on the 500-row set cover, almost entirely from strong branching (−2.8 of −3.3 s), although the learned trees are twice as large, because the root takes most of the LP time; on the dominating set, half from strong branching and half from a tree 29% smaller (−0.8 s of LP); on the 1,000-row set cover, −13 s of strong branching, −7.9 s of heuristics and −7.1 s of LP with a tree of the same size. The heuristics take 20 to 31% of the time in both study configurations, the largest part after the LP.

### What did not help

Four more ideas were measured, offline first (validation samples, 67 features):

- **More data**: the flat learning curve above.
- **Graph models.** The bipartite model of Gasse et al. (2019) on the free columns and the open rows of each node (`experiments/sc500/probe_gcnn.py`, Python only) reaches a validation accuracy of 0.273 and a score ratio of 0.764, against 0.254 and 0.743 for the perceptron. On maximum independent set, gains of this size offline came with larger trees in SCIP, and the model would cost about as much per node as the LP; it was not carried over to C. The same model computed once at the root and given to the perceptron as features of each column (the hybrid of Gupta et al. 2020) changes nothing (0.260 and 0.747).
- **Features of the state of the tree** (after Zarpellon et al. 2021: open and processed nodes, gap, position of the node in the gap, gap closed since the root, `experiments/sc500/probe_tree_features.py`): no change offline, within the difference between two training seeds. Strong branching chooses from the LP of the node alone, so the state of the tree cannot help to imitate it.
- **SCIP's restarts**, off in the study settings (`experiments/sc500/run_restarts.sh`, `settings/restarts.set`, validation, 3 seeds). Every solve restarts at the root, where reduced cost fixing fixes more than 2.5% of the columns; no tree reaches the 1,000 nodes that restarts in the tree require. The second root redoes the cut loop (separators 1.6 → 5.5 s per solve) and the heuristics, while the pseudo-costs it starts from save `relpscost` only 1.3 s of strong branching:

| Validation, 3 seeds | Nodes (all runs) | Seconds | Time ratio |
|---|---|---|---|
| `relpscost` | 85 | 5.88 | 1 |
| `relpscost`, restarts | 85 | 9.94 | 1.71 |
| `mlp32_v5` | 158 | 3.42 | 1 |
| `mlp32_v5`, restarts | 152 | 7.64 | 2.27 |

### On the dominating set and on maximum independent set

The covering features apply to the dominating set, whose rows are the closed neighbourhoods. Its samples, featurized again (`experiments/dom_er150/run_covering_features.sh`, expert and on-policy samples, validation instances, 3 seeds): the covering features raise the validation accuracy from 0.19 to 0.26 and remove 9% of the nodes and 8% of the time (ratios 0.91 and 0.92 to `mlp32_dagger1`, on 52 and 48 of the 60 runs); the estimates of the children add nothing more (0.97 and 0.98). Their cost is 0.1 ms per node.

Maximum independent set has no covering rows, and its features already hold first-order estimates of the two children (`up_mass_change`, `down_room`). Their product, and a local dominance between neighbours, were measured offline on G(125, 0.1) (`experiments/er125_p01/probe_estimates.py`): their per-node rank correlations with the strong branching gains are 0.28 for the child at 0 and 0.72 for the child at 1, 0.21 for the score, the dominance holds for 0.1% of the candidates, and the perceptron does not change (validation accuracy 0.18). The LP of the edge formulation puts most variables at ½: it says little about a single vertex, and the gains of strong branching come from structures of higher order, cliques and odd cycles, that a first-order estimate does not see. Nothing was measured in SCIP.

## Auction pilot

The test of the covering pilot on combinatorial auctions, with the generator of Gasse et al. (2019) (`covering_pilot.py generate-cauctions`, `experiments/auction/run_pilot.sh`, results in `experiments/auction/results/pilot/`): maximize the total price of the accepted bids, with at most one accepted bid per item. 20 instances of 100 items and 500 bids, the training size of Gasse et al., and 20 of 200 items and 1,000 bids, in the settings of the covering pilot.

At 100 × 500, `relpscost` needs 11 nodes, and `vanillafullstrong` explores more nodes than `relpscost` (1.76 [1.49, 2.12] per instance, 2.40 with the optimum given first): nothing to learn. At 200 × 1,000, `relpscost` needs 764 nodes (5 to 6,759) and 21 s; full strong branching explores 0.12 of its nodes, `vanillafullstrong` 0.31 [0.23, 0.43], fewer on 17 of the 20 instances. With the optimum given first: 0.09 and 0.29 [0.20, 0.44]. The margin survived the oracle, so the chain was trained at 200 × 1,000. The next section measures it again in the chain's settings: it is much smaller.

## Combinatorial auctions

The chain on combinatorial auctions (`--problem cauctions`, `experiments/ca200/`): 200 items and 1,000 bids, training seeds 1 to 60, validation 61 to 80, test 81 to 100, and 20 instances of 300 items and 1,500 bids (seeds 1 to 20) for the transfer without retraining. The bids are the vertices of their conflict graph (mean degree about 130), so the 44 features of the graph apply, and 17 packing features describe each bid through its items ([learning-to-branch.md](learning-to-branch.md#1-features)). Presolve may not aggregate bids: it merged two bids into one column or replaced a bid by a sum of others on about 7 instances in 100, and the chain needs one column per bid. `relpscost` takes the same time either way (0.98 on 5 instances).

The collection stops at 300 nodes per instance: the expert takes about 0.8 s per node, with about 130 candidates. 40 of the 60 training instances and 16 of the 20 validation instances reach the limit; the samples cover 12,396 training nodes and 4,447 validation nodes. Two perceptrons with two hidden layers of 32, 20 epochs: `mlp32` on all the features, `mlp32_graph` without the packing features. They pick the expert's candidate at 28 and 27% of the validation nodes, and have it among their first five at 67 and 65%.

**The expert's margin, measured again.** The collection expert is a copy of `vanillafullstrong` with `idempotent = TRUE`. The pilot ran `vanillafullstrong` with its default, `idempotent = FALSE`, which lets strong branching change the problem and its statistics. On three instances of the pilot, in its settings, `idempotent = TRUE` explores 103 nodes instead of 62, 214 instead of 149 and 97 instead of 94. The 20 instances of the pilot were solved again by `mis-benchmark`, with `relpscost` and with `misfullstrong_nocutoff` (the expert's choices without its pruning), SCIP seed 0 (`experiments/auction/results/recheck/`). Nodes of the expert's choices over those of `relpscost`:

| Start | Shifted geometric means | Per instance [95%] | Fewer nodes | Instances with at least 100 nodes for `relpscost` |
|---|---|---|---|---|
| none | 846 → 621 (0.73) | 0.83 [0.64, 1.14] | 15/20 | 0.69 (18 instances) |
| optimum | 555 → 499 (0.90) | 1.17 [0.85, 1.71] | 13/20 | 0.75 (15 instances) |

With the optimum given first, the expert's choices save about a quarter of the nodes on the instances with real trees. On the easiest ones, `relpscost` closes the tree in 7 to 35 nodes with its strong branching at the root, which prunes, while the choices alone need 21 to 131. The margin is much smaller than the 0.29 of the pilot.

**Validation, test and transfer.** Timed runs, one at a time, the configurations interleaved on each instance and SCIP seed (`experiments/ca200/run_benchmark.sh`), 3 SCIP seeds, all solved. Ratios to `relpscost` of the per-instance times and nodes, with 95% bootstrap intervals:

| Set | Rule | Nodes | Seconds | Time ratio | Node ratio |
|---|---|---|---|---|---|
| validation | `relpscost` | 1,609 | 22.8 | 1 | 1 |
| | `mlp32` | 1,465 | 13.1 | 0.57 [0.54, 0.60] | 0.94 [0.83, 1.10] |
| | `mlp32_graph` | 1,623 | 13.5 | 0.59 [0.55, 0.62] | 1.04 [0.91, 1.22] |
| test | `relpscost` | 1,022 | 18.5 | 1 | 1 |
| | `mlp32` | 952 | 10.3 | 0.55 [0.52, 0.58] | 1.06 [0.83, 1.45] |
| | `pscost` | 4,502 | 24.4 | 1.31 [1.16, 1.48] | 5.24 [3.91, 7.56] |
| 300 × 1,500 | `relpscost` | 6,410 | 88.5 | 1 | 1 |
| | `mlp32` | 5,914 | 61.8 | 0.70 [0.63, 0.77] | 0.92 [0.83, 1.01] |

**The learned rule makes trees of the size of those of `relpscost` in a bit more than half its time.** It is faster on every validation and test instance. It chooses about as well as `relpscost` without paying for strong branching. `pscost`, which skips strong branching too, makes trees five times larger and is slower than `relpscost`; the learned rule takes 0.42 [0.38, 0.46] of its time and 0.20 of its nodes. On the test, the shifted mean and the per-instance ratio of the nodes disagree (952 against 1,022, but 1.06) because of the small trees, which `relpscost` closes fast. The packing features add little to those of the graph; `mlp32` was kept for the test on the validation. On the larger instances, the lead shrinks to 0.70 (faster on 19 of the 20 instances), as on Barabási–Albert graphs, and features and inference take 13% of the time instead of 8 to 9%.

**`relpscost` near the root.** The learned rule loses nodes on the easiest instances, where the strong branching of `relpscost` at the root closes the tree early. The hybrid tried on set cover ([Headroom of imitation and strong branching near the root](#headroom-of-imitation-and-strong-branching-near-the-root)) hands the nodes of depth below D to `relpscost` (configurations `mlp32_D1` and `mlp32_D2` of `run_benchmark.sh`, results in `experiments/ca200/results/fallback/`). Validation instances, 3 SCIP seeds, the four configurations interleaved, all solved; ratios to the learned rule alone, with 95% intervals:

| D | Time ratio | Node ratio |
|---|---|---|
| 1 (root only) | 1.07 [1.04, 1.10] | 0.92 [0.89, 0.97] |
| 2 | 1.12 [1.09, 1.16] | 0.92 [0.87, 0.97] |

The trees are 8% smaller, but strong branching at the top of the tree costs more than the nodes it saves: as on set cover, the learned rule alone remains the fastest. `relpscost` and the learned rule explore the same trees as in the first validation session, with the same time ratio (0.57).
