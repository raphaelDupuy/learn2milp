# Learn2MILP

How fast a MILP solver proves optimality depends largely on which variable it branches on at each node. The most reliable choice, strong branching, is too expensive to run everywhere. Learn2MILP trains a small neural network to imitate it from solver data and calls it at every node of SCIP 10.1, in C, while the solver still proves optimality. The learned rule solves four combinatorial problems **1.6 to 2.9 times faster** than SCIP's default branching rule, and with three fixed solver settings, maximum independent set solves **3.3 to 7 times faster** than SCIP as shipped. Stack: C and C++17 (SCIP plugins), CMake, Python and PyTorch for training.

A personal research project, built and run alone on one 8-core machine.

![Learned rule against relpscost on the four problems](docs/figures/overview.png)

*Solving time of the learned rule over that of `relpscost`, SCIP's default branching rule, with the same settings: geometric mean over the test instances, 95% bootstrap intervals. Blue: instances of the training size. Orange: larger instances, without retraining.*

## Terms

- **Strong branching** scores a candidate variable by solving the LPs of the two children it would create. It makes small trees, at the cost of two LP solves per candidate and node.
- **`pscost`** branches on pseudo-costs: the average bound change each variable gave when it was branched on before. It costs almost nothing, and makes larger trees.
- **`relpscost`**, SCIP's default, runs strong branching on a variable until its pseudo-costs are reliable, then switches to pseudo-costs.
- **Cuts** are inequalities added to tighten the LP. **Gomory cuts** are generic; **odd-cycle cuts** come from the odd cycles of a graph, and suit independent sets. **Clique lifting** is a SCIP presolve option, off by default, that merges edge constraints into clique constraints.
- **Headroom** is what a perfect imitation of the expert could still gain over the learned rule.

## Results

### What works

**The learned branching rule is faster than SCIP's on every problem it was trained on.**
- It is 1.6 to 2.9 times faster than `relpscost` on every test set of the four problems: maximum independent set, minimum dominating set, set cover and combinatorial auctions.
- It does more than skip strong branching. On maximum independent set, it is also 1.6 and 1.9 times faster than `pscost`, which never runs strong branching.
- Tuning `relpscost` does not close the gap. With its parameters chosen on validation instances for each problem, the learned rule is still 1.4 to 2.1 times faster on 11 test and larger sets.

**Combined with fixed solver settings, it is 3.3 to 7 times faster than SCIP as shipped** on nine test sets of maximum independent set.
- The settings are no Gomory cuts, odd-cycle cuts at the nodes, and clique lifting. Alone, they make SCIP 1.05 to 2.9 times faster.
- With these settings, the learned rule is 1.5 to 3.8 times faster than `relpscost`, and its lead shrinks less with the size.

**Inference pays for itself.** Features and inference take 2.7 to 4.9% of the solving time on maximum independent set, and 8 to 13% on auctions.

### What transfers

- **Larger instances, without retraining.** Graphs up to twice the training size, which take minutes to an hour per instance, solve 1.3 to 2 times faster than with `relpscost`; set cover with twice the rows 1.7 times, auctions with 1.5 times the items 1.5 times.
- **Real graphs (DIMACS).** On the 28 graphs that need more than one node and that `relpscost` solves within a minute, the learned rule is 1.7 times faster, and slower on none. On the hardest graphs, it does no better than `relpscost`.

### What does not pay

- **Learning cut decisions.** On maximum independent set, a lookahead expert closes no more gap at the root than SCIP's own cut selector, and choosing the separators per instance gains only a few percent over the best fixed choice. The gain on the cut side comes from the fixed settings above. Cut selection at the nodes was not measured.
- **Better imitation.** In the final configuration, a perfect imitation of the expert would remove at most 16% of the nodes. Going further would take a training signal other than the expert's choices.
- **The job shop.** Given the optimum first, the expert's choices do no better than `relpscost`: there was nothing to learn in the branching.

## How it compares

- **Gasse et al. (2019)** trained a bipartite graph network on the same kind of instances. Measured in SCIP 6, their learned rules were slower than `relpscost` beyond the training size: 1.74 times slower at 1,000 vertices.
  - On their instances, in SCIP 10.1 and one setup, our version of their bipartite model is 1.4 times faster than `relpscost`, and the perceptron 2.2 times faster.
  - On our denser graphs, the bipartite model is slower than `relpscost` from 250 vertices on, while the perceptron stays faster.
- **Gupta et al. (2020)** kept graph networks for the root and a perceptron elsewhere, because of the cost of inference on CPU. Here a perceptron alone, evaluated in C, costs under 5% of the time.

What this project adds to the usual setting:
- The learned rule is measured against a tuned configuration with cuts at the nodes, not only in the setting of the training samples.
- The baseline is tuned too: the parameters of `relpscost` are chosen on validation instances, for each problem.
- The gain is split into strong branching saved and better choices, by a comparison with `pscost`.
- The headroom of imitation is measured.
- The rule is carried over to four problems with the same chain.
- Every solved run is checked against the others for the optimum. That check found a bug in SCIP 10.1.0's presolve, now worked around.

## Limits and next steps

- **The lead does not reach the hardest real graphs.** On the DIMACS graphs that `relpscost` does not solve within a minute, the learned rule takes 0.86 of the time of `relpscost` on the 10 that both solve, from 0.24 to 1.45. It fails on 2 graphs that `relpscost` solves within the hour, one on the primal side and one in the proof, and fails again on both with two more SCIP seeds. The other hard graphs were run with one seed.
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

## Engineering

- **SCIP plugins in C**: the expert and learned branching rules, a lookahead cut selector, a separation gate and a node logger.
- **One feature code for training and solving.** The features and the model are written in C and linked into both the sample collector and the solver, so the rule sees exactly what it was trained on. C and Python agree to 1e-14.
- **Command line tools**: generators for each problem, `mis-collector`, `mis-featurizer`, `mis-benchmark`, and an interactive menu (`learn2milp`). Built with CMake.
- **32 tests** (`ctest`), including checks of SCIP's optimum against enumeration on small instances of every problem.
- **Reproducible runs**: every instance comes from an explicit seed, every result table is in `experiments/`, and the scripts that produced it are next to it.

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
| [Other problems](docs/results/other-problems.md) | choosing a problem, job shop, dominating set, set cover, combinatorial auctions, tuned `relpscost` |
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

## License

MIT, see [LICENSE](LICENSE). SCIP itself is under the Apache 2.0 license.
