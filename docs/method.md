# Learning a branching rule

The first learned rule ranks the branching candidates of a node with a small neural network and branches on the best one. It imitates the full strong branching expert recorded by the data collection (see [command-line-tools.md](command-line-tools.md#mis-collector-strong-branching-samples)). Results are in [results/mis.md](results/mis.md) for maximum independent set and in [results/other-problems.md](results/other-problems.md) for the other problems.

## Branching in SCIP

At each node, the LP solution has fractional variables, say $`x_j = 0.4`$. Branching picks one of them and creates two children, $`x_j = 0`$ and $`x_j = 1`$. A good choice raises the LP bound in both children, so that they are pruned sooner and the tree stays small. Three rules matter here.

- **Full strong branching** solves, for every candidate, the LPs of its two children (with a limit on simplex iterations) and measures the gain of the bound on each side. The score of a candidate is the product of its two gains, which favours variables that move both children. It usually gives the smallest trees of the three, and costs two LPs per candidate at every node: on set cover with 1,000 columns, about one node per second. It is the expert that the data collection records and that the learned rule imitates (`misfullstrong`).
- **Pseudo-cost branching** (`pscost`) keeps, for every variable, the mean gain of the bound per unit of change observed each time the search branched on it, downwards and upwards, and predicts the gain of a candidate from it without solving any LP. It is cheap, but knows nothing at the start of the search.
- **Reliability pseudo-cost branching** (`relpscost`, SCIP's default, Achterberg, Koch and Martin 2005) combines the two. The pseudo-costs of a variable are reliable once it has been observed a few times (between `branching/relpscost/minreliable` and `maxreliable`, 1 and 5 by default, depending on what strong branching has cost so far). A candidate with reliable pseudo-costs is scored with them; the others are scored by strong branching, whose results feed their pseudo-costs. Strong branching stops after a few candidates in a row without a better score (`maxlookahead`) and its simplex iterations are bounded. The score also takes, with small weights, the conflicts, inferences and cutoffs the variable has caused.

Strong branching has side effects, which come from the LPs it solves and not from the choice of the variable. In SCIP's `fullstrong` and `relpscost`, a child found infeasible, or whose bound reaches the cutoff (the value of the incumbent), fixes the variable to the other side, and the node is pruned when both children of a candidate are. The expert of the project, like SCIP's `vanillafullstrong`, keeps only the pruning of the node: it does not branch when both children of its chosen candidate are cut off. `misfullstrong_nocutoff` makes the same choices without this pruning: it explores the tree that a perfect imitation of the expert's choices would explore, the target of imitation.

`relpscost` therefore spends its strong branching at the top of the tree, until the pseudo-costs become reliable, and then branches almost for free. When the trees are small, most nodes are near the top, and strong branching is most of its time; when they are large, it is spread over many nodes. The learned rule solves no LP to choose: it costs the features and the model at every node, and wins when that is cheaper than the strong branching it replaces, or when its trees are smaller.

## 1. Features

`mis-featurizer` turns the samples collected on one instance into a training table, `NAME.sb.features.csv`, with one row per candidate: the features and the expert's answer (`score`, `expert_rank`, `expert_selected`).

```bash
scripts/featurize_strong_branching.sh build/mis-featurizer INSTANCE_DIR SAMPLES_DIR OUTPUT_DIR 4
```

Each candidate is described by 44 features computed from the graph, the state of every vertex, the LP values of the candidates and the history of the search, and by 23 more on the covering problems:

- **version 1**: LP value and fractionality, degree in the graph and among the free or fractional vertices, sum and maximum of the LP values of its neighbours, tight edges, triangles of fractional neighbours, values relative to the other candidates, and the depth and size of the node;
- **version 2**: the LP values two steps away, the room left for the neighbours to grow if the candidate is set to 0, the LP weight of cliques through the candidate (a clique of weight 1 is a tight clique inequality) and the rank of the candidate among those of the node;
- **version 3**: what the search has learned about the candidate (pseudo-costs and their number of observations, inferences, cutoffs, conflict score) and the distance of the node to the incumbent;
- **version 4**, 14 covering features, for the problems whose constraints are covering rows (at least one variable of the row at 1): the closed neighbourhoods of the dominating set, the rows of set cover. They describe the objective coefficient of the candidate, the rows it covers that no variable fixed to 1 covers yet, how many of them are tight in the LP, how many free and fractional variables they have, the candidate's share of their LP activity, the coverage lost at first order if the candidate is set to 0, and the ratio of the greedy set cover heuristic (cost over open rows). They are 0 without covering rows and are not written in the tables of the maximum independent set, which keep 44 columns;
- **version 5**, 9 first-order estimates of the two children, also from the covering rows: when the candidate goes to 0, the coverage its open rows lose, bought back from the cheapest other column that can grow, and the resulting change of the objective; when it goes to 1, the cost of the columns it makes useless (every open row of theirs is one of its rows) and the resulting change; their product, in the form of the strong branching score, and its rank; the candidate's share of the LP objective; and whether a cheaper free column covers all its open rows. On set cover they follow the gains strong branching measures closely (per-node rank correlation 0.9);
- **version 6**, 17 packing features, for the problems whose constraints are packing rows (at most one variable of the row at 1): the items of the combinatorial auction. They describe the price of the candidate, alone and per item, the items it asks for, how many of them are saturated in the LP, its share of their LP activity and how many candidates compete for them, and first-order estimates of the two children: at 1, the LP profit of the conflicting bids that must go to 0; at 0, the profit one conflicting bid regains in the room the candidate leaves. They are 0 without packing rows and are only written in the tables of the combinatorial auction.

On set cover, the graph has no edges, so the features of the graph are constant. On the combinatorial auction, the graph is the conflict graph of the bids, so the features of the graph describe the bids that ask for a common item. They are listed in `include/learning/MISBranchingFeatures.h`.

The features are implemented once, in C, and that single function is used both by the featurizer and by the learned rule inside SCIP. The featurizer computes all of them; the learned rule computes only the blocks the model reads (graph, covering, estimates), with the same values. A test checks that the features recomputed from the collected files are identical, bit for bit, to the ones computed during the solve: training and inference cannot disagree on what a feature means. After a change of the feature set, the tables are recomputed in seconds; the samples do not need to be collected again.

## 2. Training

The Python code lives in `ml/` and uses [uv](https://docs.astral.sh/uv/) for its environment:

```bash
uv sync

uv run python ml/train_branching_model.py \
    --train data/processed/features/er125_p01/train \
    --valid data/processed/features/er125_p01/valid \
    --hidden 32 32 \
    --output experiments/er125_p01/models/mlp32.model
```

`--hidden` takes the sizes of the hidden layers; with no value, the model is linear. Training keeps the [usable samples](data-format.md#strong-branching-samples), in which the expert's choice is meaningful, and minimizes a cross-entropy: among the candidates of a node, the one chosen by the expert should get the highest score.

The script reports, on the validation set, how the decisions of the model compare with the expert's: `accuracy` (same candidate), `top5` (the expert's candidate is among the model's five best) and `score ratio` (strong branching score of the model's candidate divided by the best score of the node; 1 means as good as the expert). It writes the model as a text file, checks that this file reproduces the decisions of the trained network, and stores the training history next to it as JSON.

`--train` and `--valid` accept several directories, aggregated into one dataset; the metrics are also reported per validation directory. The candidates of all samples are stored one after the other, without padding, so that a family with many candidates per node does not inflate the others: training on Erdős–Rényi and Barabási–Albert samples together (200,000 samples, see [results/mis.md](results/mis.md#2-the-learned-rule-against-scips-rules)) peaks at 5.3 GB.

### Graph models

By default every candidate is scored on its own (a multilayer perceptron). With `--graph-layers K`, the network is a graph neural network over the candidates of the node, linked by the edges of the graph between them: the `--hidden` layers transform each candidate, then each of the K graph layers computes

```math
h'_v = \mathrm{ReLU}\big(W h_v + W_N\, \overline{h}_{N(v)} + W_G\, \overline{h} + b\big),
```

where $`\overline{h}_{N(v)}`$ is the mean state of the candidate neighbours of $`v`$ (0 if it has none) and $`\overline{h}`$ the mean state of all the candidates of the node; a linear layer gives the score. Means rather than sums keep the scale independent of the degree, which varies widely on Barabási–Albert graphs.

```bash
uv run python ml/train_branching_model.py \
    --train data/processed/features/ba200_k8/train \
            data/processed/features/ba200_k8_mix1/train \
    --valid data/processed/features/ba200_k8/valid \
            data/processed/features/ba200_k8_mix1/valid \
    --hidden 32 --graph-layers 2 \
    --output experiments/ba200_k8/models/gnn32x2_ba1.model
```

The samples need no new collection: the feature tables keep the vertex of every candidate, and the edges between candidates are read from the instance files, found by name under `--instances` (`data/instances` by default). A graph model is written in version 2 of the model format (`graph_layer` entries, see `ml/branching_model_file.py`); a model without graph layer is still written in version 1, byte for byte as before.

With `--bipartite-rounds K`, the network follows Gasse et al. (2019) instead: a bipartite graph of variables and constraints. For MIS, the constraints are the edges $`x_u + x_v \le 1`$; the graph of a node keeps the free vertices and the edges between two free vertices (an edge with a fixed end constrains nothing). A vertex starts from its candidate features (zero for a free vertex that is not a candidate) and from six vertex inputs: its state (free at 0, free at 1, fractional), LP value, degree and number of free neighbours; a constraint starts from its slack $`1 - x_u - x_v`$, whether it is tight, and how many of its ends are fractional. The `--hidden` layers embed the vertices, one layer embeds the constraints, then each round updates the constraints from their two vertices and the vertices from their constraints,

```math
t' = \mathrm{ReLU}\Big(P\, \mathrm{mean}_{s}\, \mathrm{ReLU}(L t + R s + b_h) + Q t + b\Big),
```

and a linear layer scores each candidate from its vertex state. The vertex states are read from the raw samples (`data/raw/strong_branching/X` for the features of `data/processed/features/X`), so no new collection is needed. Such a model is written in version 3 of the model format. The constraint duals, which Gasse et al. also use, are not recorded in the samples.

### Lookback

With strong branching, the best candidate of a node is often one of the second-best candidates of its parent (the lookback property, Gupta et al. 2022). In the validation samples, this holds for 15 to 20% of the parent–child pairs, and the perceptrons pick one of the parent's second-best candidates at only a quarter of those nodes. Two options of the training script, from that paper, take it into account:

- `--smoothing ε` replaces the one-hot target by $`1 - \varepsilon`$ on the expert's choice and $`\varepsilon`$ shared by the second-best candidates of the node (ties with the best included);
- `--lookback-weight λ` adds, on the samples whose expert choice is one of the parent's second-best candidates, $`\lambda`$ times the cross-entropy between the child's distribution and the model's own distribution at the parent, restricted to the child's candidates (the Parent-as-Target term; the parent's scores are a fixed target, without gradient, and the term is averaged over the samples where it applies).

The parent of a sample is found through the node identifiers of the raw samples (`data/raw/strong_branching/X`). With both options at 0, the default, the loss is the plain cross-entropy.

Training on the CPU, the default, is reproducible bit for bit. `--device cuda` trains on the GPU, about four times faster per epoch for a graph model; it needs a CUDA build of PyTorch, which the project's environment does not install, and its results are not reproducible bit for bit (the GPU sums in parallel, in no fixed order). SCIP, the collection and the evaluation inside SCIP always run on the CPU.

## 3. Evaluation inside SCIP

The `mislearned` rule loads a model file and evaluates it in C at every node. A model names the features it reads, which may be any subset of the computed ones: models trained before a feature was added keep working, and a model that names an unknown feature is refused. `--features` of the training script selects the features of a model.

```bash
./build/mis-benchmark \
    --instances data/instances/er125_p01/test \
    --rules relpscost,mislearned \
    --model experiments/er125_p01/models/mlp32.model \
    --seeds 0,1,2 \
    --output experiments/er125_p01/results/test_learned_mlp32.csv
```

The rule scores all the candidates of a node at once (`MISevaluateBranchingModelOnNode`), which graph models need; a multilayer perceptron gives the same scores as before, bit for bit. On real samples, the scores computed in C agree with those of the Python model file to about $`10^{-14}`$ for a graph model and $`10^{-7}`$ for a bipartite one (whose constraint inputs are rounded to single precision in Python), with the same choice at every node; tests solve an instance with each kind of model while an independent implementation recomputes every score.

With `--strong-branching K`, the rule runs strong branching, as the `misfullstrong` expert does, on the K candidates the model scores highest, then branches on the best of them by strong branching score, or prunes the node when strong branching proves that its bound reaches the cutoff. The candidates are evaluated in the order of the LP candidates and the first best one wins, so that with as many candidates as the node has the rule makes the expert's decisions exactly (a test checks it). Strong branching costs two LP solves per evaluated candidate; it gives back the pruning that a learned rule alone cannot do (see [results/mis.md](results/mis.md#3-how-much-better-imitation-could-do)). With `--fallback-depth D`, the rule does not run at the nodes of depth below D, and SCIP calls the rule of next priority, `relpscost`: strong branching, with all its side effects, near the root, and the model below (see [results/other-problems.md](results/other-problems.md#7-what-holds-on-every-problem)).

A model can also be tried on one instance, or compared with other rules and models, from the [interactive menu](interactive-menu.md).

## 4. On-policy samples

The first dataset only contains nodes visited by the expert's own search. Inside the solver, a learned rule makes different choices and reaches nodes that the expert never visits, on which it was not trained. With `--policy-model`, the collector lets a trained model drive the search while full strong branching still labels every visited node (the DAgger scheme):

```bash
./build/mis-collector \
    --instance INSTANCE.mis \
    --output-dir OUTPUT_DIR \
    --policy-model experiments/er125_p01/models/mlp32.model
```

The policy may be a multilayer perceptron or a graph model. The tables have the same format, and the metadata records the model and its agreement with the expert (see [data-format.md](data-format.md#strong-branching-samples)). Nodes that strong branching proves prunable are still pruned, so the tree is smaller than the one the model explores on its own.

`scripts/collect_on_policy.sh DATASET MODEL NAME [BUILD_DIR] [JOBS]` collects and featurizes such samples for the training and validation instances of a dataset, into `data/raw/strong_branching/DATASET_NAME` and `data/processed/features/DATASET_NAME`; `experiments/er125_p01/collect_on_policy.sh` is the same for `er125_p01`, and `experiments/dom_er150/collect_on_policy.sh` for the dominating set, whose problem it passes to the collector. A new model is then trained on the expert's samples and the on-policy ones together:

```bash
experiments/er125_p01/collect_on_policy.sh experiments/er125_p01/models/mlp32.model dagger1 build 4

uv run python ml/train_branching_model.py \
    --train data/processed/features/er125_p01/train \
            data/processed/features/er125_p01_dagger1/train \
    --valid data/processed/features/er125_p01/valid \
            data/processed/features/er125_p01_dagger1/valid \
    --hidden 32 32 \
    --output experiments/er125_p01/models/mlp32_dagger1.model
```
