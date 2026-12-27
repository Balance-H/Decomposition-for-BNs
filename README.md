# Decomposition for Bayesian Networks: Local and Parallel Inference

Pei Heng, Xinyi Hu and Yi Sun · IEEE TPAMI (2026) · [DOI](https://doi.org/10.1109/TPAMI.2026.3704481) · [Author manuscript](https://arxiv.org/abs/2607.04650)

**The default branch runs the current Python implementation.** For the original public notebooks, use the [legacy/paper-2026 branch](https://github.com/Balance-H/Decomposition-for-BNs/tree/legacy/paper-2026), the fixed [paper-2026 tag](https://github.com/Balance-H/Decomposition-for-BNs/tree/paper-2026) or [commit 3a8e882a5b0c21d9238dc5550e0779eed327d962](https://github.com/Balance-H/Decomposition-for-BNs/commit/3a8e882a5b0c21d9238dc5550e0779eed327d962). This is a pre-refactor snapshot. The exact execution environment, seeds and provenance of the journal trials remain unverified. See [legacy dependencies and hardware](CHANGELOG.md#paper-2026).

## Run

Use a fresh Python 3.13 environment and run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python -m experiments.run prepare
python -m experiments.run all --smoke --out results/smoke
```

Figure 2 uses NumPy until the optional library is built. To use the **optional C kernel** measured in the v2.1.0 comparison, run `python -m bn_decomp.build_counts` first with GCC or Clang available. Use `--cc PATH` to choose a compiler. Both serial and parallel fits use the same backend. Build locally on each machine.

```sh
python -m experiments.run all --jobs 4 --out results/new
python -m experiments.plot results/new
python -m unittest discover -s tests -v
```

Replace `all` with `fig2`, `fig3`, `fig4` or `table2` to run one study. The [protocol](experiments/protocol.json) fixes all networks, sizes and seeds. Figures 3 and 4 cover ten binary and four Gaussian networks respectively, with six sample sizes and 100 trials per group. Only independent Figure 3 and 4 trials use `--jobs`. Tests run separately.

`prepare` checks the pgmpy 1.0.0 wheel and 15 example files by SHA-256. For offline use, point `--data-dir` at a prepared cache or use matching installed pgmpy resources. Only graph structure is used. See [network sources](https://www.bnlearn.com/bnrepository/) and [notices](THIRD_PARTY.txt).

## Matched benchmarks

Use a full Git clone containing [v2.0.0](https://github.com/Balance-H/Decomposition-for-BNs/releases/tag/v2.0.0). Build the optional kernel above to reproduce the v2.1.0 measurements.

```sh
python -m experiments.paired all --out results/paired
```

This loads the fixed v2.0.0 code from local Git history. Both versions receive identical inputs, with alternating or rotating measurement order. Use `--resume` on the same command and machine to skip completed trials. Add `--retry-failed` to retry the same seeds while retaining earlier attempts. Use a separate output directory per run.

| New measurements | Timing and scope |
| --- | --- |
| [Figure 2](results/paired-v2.1.0/fig2/summary.csv) | Six binary networks × 100 fits on 150,000 samples, up to nine workers. With the C kernel, mean serial/parallel fit ratios were **1.98–3.82×**. |
| [Table II](results/paired-v2.1.0/table2/summary.csv) | Pathfinder, 1,000 samples. Three methods × 100 queries at each of 2, 5, 10, 15, 20 and 25 dimensions. Total local inference time including preparation fell from **40.25 s to 17.24 s** across 600 queries. |

[Paired records](results/paired-v2.1.0) · [Method, timing boundaries and limitations](CHANGELOG.md) · [Original v2.0.0 Python results](results/reference)

These measurements are new Python runs. The Figure 3 and 4 generation, learning and distance calculations are unchanged in v2.1.0. The [v2.0.0 README](https://github.com/Balance-H/Decomposition-for-BNs/blob/v2.0.0/README.md#model-and-timing-conventions) documents the statistical conventions and earlier results.

## Library example

```python
import networkx as nx
import numpy as np
from bn_decomp.discrete import local_mle, random_model, sample
from bn_decomp.inference import Decomposition
from bn_decomp.tree import build_tree

g = nx.DiGraph([("a", "b"), ("b", "c"), ("b", "d")])
rng = np.random.default_rng(2026)
data = sample(random_model(g, rng), 1000, rng)
tree = build_tree(g)
engine = Decomposition(tree, local_mle(g, tree, data))
print(engine.query(["d", "a"], evidence={"c": 1}))  # axes d, a
```

The general query API materializes the requested array. Use `joint_blocks` for large unconditional marginals. Exact inference can still be exponential in treewidth and query dimension.
