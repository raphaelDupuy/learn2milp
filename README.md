# Learn2MILP

A branching rule learned from solver data, running inside SCIP 10.1, that solves combinatorial problems exactly in less time than SCIP's default rule. A small perceptron imitates full strong branching. Its features and inference are written in C and called at every node, and the solver still proves optimality.

The rule was built on maximum independent set, then carried over to the minimum dominating set, set cover and combinatorial auctions. A fifth problem, the job shop, stopped at a pilot.

![Learned rule against relpscost on the four problems](docs/figures/overview.png)

*Solving time of the learned rule over that of `relpscost`, SCIP's default branching rule, with the same settings: geometric mean over the test instances, 95% bootstrap intervals. Blue: instances of the training size. Orange: larger instances, without retraining.*

## Results

**Branching can be learned from solver data.**
- The learned rule is faster than `relpscost` on every test set of every problem, at 0.35 to 0.62 of its time at the training size.
- The gain is more than the cost of strong branching saved. On maximum independent set, the rule also beats `pscost`, which never runs strong branching: 0.63 and 0.52 of its time.
- Tuning `relpscost` does not close the gap. On maximum independent set, its best reliability parameters, chosen on validation instances, take 0.73 to 1.04 of the time of its defaults, and the learned rule takes 0.45 to 0.72 of the time of the tuned `relpscost` on six test sets.

**The cut decisions measured leave little to learn.**
- On maximum independent set, a lookahead expert closes no more gap at the root than SCIP's own cut selector.
- Choosing the separators per instance gains only a few percent over the best fixed choice.
- The gain on the cut side comes from fixed settings: no Gomory cuts, odd-cycle cuts at the nodes, and SCIP's clique lifting. Cut selection at the nodes was not measured.

**Learned branching and these settings add up.**
- Together, they take 0.14 to 0.30 of the time of SCIP as shipped, on nine test sets of maximum independent set. The settings alone take SCIP to 0.35 to 0.95 of its time.
- With cuts at the nodes, the learned rule takes 0.26 to 0.67 of the time of `relpscost` with the same settings, and its lead shrinks less with the size.

**The rule holds on larger instances and on real graphs without retraining.**
- Graphs up to twice the training size, which take minutes to an hour per instance, keep 0.49 to 0.77 of the time of `relpscost`.
- Set cover with twice the rows keeps 0.58, and auctions with 1.5 times the items keep 0.67.
- On real graphs (DIMACS), the gain carries over wherever there is a tree to explore: 0.59 of the time of `relpscost` on the 28 graphs that need more than one node and that it solves within a minute, and slower on none. On the 19 hard graphs run, it does no better than `relpscost`: 0.86 of its time on the 10 that both solve, from 0.24 to 1.45, and it fails on 2 that `relpscost` solves.
- On the job shop there was nothing to learn: given the optimum first, the expert's choices do no better than `relpscost`.

**Inference pays for itself.** Features and inference take 2.7 to 4.9% of the solving time on maximum independent set, and 8 to 13% on auctions.

**Better imitation would not pay.** In the final configuration, a perfect imitation of the expert would remove at most 16% of the nodes. Going further would take a training signal other than the expert's choices.

## How it compares

- **Gasse et al. (2019)** trained a bipartite graph network on the same kind of instances. Measured in SCIP 6, their learned rules were slower than `relpscost` beyond the training size: 1.74 times slower at 1,000 vertices.
  - On their instances, in SCIP 10.1 and one setup, our version of their bipartite model takes 0.70 of the time of `relpscost`, and the perceptron 0.46: the perceptron is 1.5 times faster.
  - On our denser graphs, the bipartite model is slower than `relpscost` from 250 vertices on, while the perceptron stays faster.
- **Gupta et al. (2020)** kept graph networks for the root and a perceptron elsewhere, because of the cost of inference on CPU. Here a perceptron alone, evaluated in C, costs under 5% of the time.

What this project adds to the usual setting:
- The learned rule is measured against a tuned configuration with cuts at the nodes, not only in the setting of the training samples.
- The baseline is tuned too: the reliability parameters of `relpscost` are chosen on validation instances.
- The gain is split into strong branching saved and better choices, by a comparison with `pscost`.
- The headroom of imitation is measured.
- The rule is carried over to four problems with the same chain.
- Every solved run is checked against the others for the optimum. That check found a bug in SCIP 10.1.0's presolve, now worked around.

## Limits and next steps

- **The lead does not reach the hardest real graphs.** On the DIMACS graphs that `relpscost` does not solve within a minute, the learned rule takes 0.86 of the time of `relpscost` on the 10 that both solve, from 0.24 to 1.45. It fails on 2 graphs that `relpscost` solves within the hour, one on the primal side and one in the proof. These runs use one SCIP seed.
- **`relpscost` was tuned on maximum independent set only.** On the other problems, it runs with SCIP's default reliability parameters.
- **Training instances are small.** They solve in seconds; the larger sets test the transfer.
- **Imitation has reached its limit here.** What remains to try are training signals tied to the whole search.

## How it works

1. `mis-generator` and the other generators write instances from explicit seeds.
2. `mis-collector` solves them with full strong branching and records the score of every candidate at every node.
3. `mis-featurizer` computes the features of each candidate:
   - 44 from the graph, the LP and the search history;
   - for set cover, features of the covering rows;
   - for auctions, features of the packing rows.
4. `ml/train_branching_model.py` trains a ranking model in PyTorch and exports its weights.
5. In SCIP, the `mislearned` rule computes the same features in C and branches on the best-ranked candidate. C and Python agree to 1e-14.

The method is in [Learning a branching rule](docs/method.md).

## Quick start

After [installing SCIP and building the project](docs/installation.md):

```bash
# Generate an instance, then solve it with relpscost and with the learned rule
mkdir -p data/quickstart
./build/mis-generator single --n 125 --p 0.1 --seed 1 --output data/quickstart/g125.mis
./build/mis-benchmark --instances data/quickstart --rules relpscost,mislearned \
    --model experiments/er125_p01/models/mlp32_h2.model --output results_study.csv

# The same in the final configuration (cuts at the nodes)
./build/mis-benchmark --instances data/quickstart --rules relpscost,mislearned \
    --model experiments/er125_p01/models/mlp32_h2.model \
    --parameters experiments/cuts/settings/oddcycle_cliquelifting_nogomory.set \
    --output results_final.csv

# Or try rules and models from the interactive menu
./build/learn2milp
```

## Documentation

| Document | Content |
|---|---|
| [Installation](docs/installation.md) | SCIP 10.1 from source, build, tests, Python environment |
| [Interactive menu](docs/interactive-menu.md) | `learn2milp`: generate, solve, compare rules, inspect datasets |
| [Command line tools](docs/command-line-tools.md) | generators, collector, featurizer, benchmark, dataset scripts |
| [Data formats](docs/data-format.md) | instances, strong branching samples, training tables, result tables |
| [Learning a branching rule](docs/method.md) | how SCIP branches, features, training, the `mislearned` rule, on-policy samples |
| [Maximum independent set](docs/results/mis.md) | the learned rule against SCIP's rules, headroom of imitation, cutting planes, final configuration, larger graphs, setting of Gasse et al. |
| [Other problems](docs/results/other-problems.md) | choosing a problem, job shop, dominating set, set cover, combinatorial auctions |
| [Measurement protocol](docs/results/protocol.md) | runs, means, ratios and intervals, choices made on the test instances, exactness checks |

## Project structure

```text
learn2milp/
├── docs/            documentation and figures
├── data/            instances and datasets (not versioned)
├── experiments/     dataset recipes, trained models, settings, result tables, pilots
├── include/, src/
│   ├── branching/   SCIP branching rules (expert, learned)
│   ├── cuts/        cut selector, separation gate and node logs (SCIP plugins)
│   ├── generators/  graph families and Taillard's job-shop generator
│   ├── io/          file formats
│   ├── learning/    features and model evaluation (C)
│   ├── problems/    MILP models of each problem
│   ├── services/    generation, collection, featurization, benchmark
│   └── ui/          interactive menu
├── ml/              training (Python)
├── scripts/         batch collection and featurization
└── tests/           unit tests and exactness checks against enumeration
```
