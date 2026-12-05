"""Instances of Gasse et al. (2019) for maximum independent set, written three ways.

Runs the Graph class and generate_indset of their 01_generate_instances.py,
read from a clone of https://github.com/ds4dm/learn2branch (commit 57e8260,
MIT license), without importing its other modules. For each seed:
- gasse_n<N>_a<A>_seed<S>.lp: their clique formulation (greedy clique partition);
- gasse_n<N>_a<A>_seed<S>_edges.lp: one constraint per edge of the same graph;
- gasse_n<N>_a<A>_seed<S>.mis and .mis.meta: the same graph for mis-benchmark.

Usage, from the repository root:
  git clone https://github.com/ds4dm/learn2branch /path/to/learn2branch
  ~/.local/bin/uv run --with numpy python experiments/gasse/generate_instances.py \
      /path/to/learn2branch/01_generate_instances.py 1000 4 81,82,83,84,85,86,87,88,89,90 \
      data/instances/gasse_lp/ba1000_k4
"""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

source, n, affinity, seeds, out = sys.argv[1:]
text = Path(source).read_text()
code = text[text.index("class Graph"):text.index("def generate_setcover")]
scope = {"np": np, "combinations": combinations}
exec(code, scope)
out = Path(out)
out.mkdir(parents=True, exist_ok=True)
for seed in map(int, seeds.split(",")):
    graph = scope["Graph"].barabasi_albert(int(n), int(affinity), np.random.RandomState(seed))
    stem = out / f"gasse_n{n}_a{affinity}_seed{seed}"
    scope["generate_indset"](graph, f"{stem}.lp")
    edges = sorted((int(u), int(v)) for u, v in graph.edges)
    with open(f"{stem}_edges.lp", "w") as f:
        f.write("maximize\nOBJ:" + "".join(f" + 1 x{v+1}" for v in range(len(graph))) + "\n\nsubject to\n")
        for i, (u, v) in enumerate(edges):
            f.write(f"E{i+1}: + x{u+1} + x{v+1} <= 1\n")
        f.write("\nbinary\n" + " ".join(f"x{v+1}" for v in range(len(graph))) + "\n")
    with open(f"{stem}.mis", "w") as f:
        f.write(f"MIS_INSTANCE 1\nn {len(graph)}\nm {len(edges)}\n")
        f.writelines(f"{u} {v}\n" for u, v in edges)
    with open(f"{stem}.mis.meta", "w") as f:
        f.write('INSTANCE_METADATA 1\nproblem_type "MIS"\ngenerator_type "gasse_barabasi_albert"\n'
                f'generator_version "1.0"\nseed {seed}\nparameter.k "{affinity}"\nparameter.n "{n}"\n')
    cliques = sum(1 for line in open(f"{stem}.lp") if line.startswith("C"))
    print(f"seed {seed}: {len(edges)} edges, {cliques} clique constraints")
