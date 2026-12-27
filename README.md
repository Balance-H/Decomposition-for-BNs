# Decomposition for Bayesian Networks: Local and Parallel Inference

Pei Heng, Xinyi Hu and Yi Sun · IEEE TPAMI (2026) · [DOI](https://doi.org/10.1109/TPAMI.2026.3704481) · [Author manuscript](https://arxiv.org/abs/2607.04650)

**For the historical experiments use [paper-2026](https://github.com/Balance-H/Decomposition-for-BNs/releases/tag/paper-2026).**
This pre-refactor snapshot fixes the public notebooks at [3a8e882a5b0c21d9238dc5550e0779eed327d962](https://github.com/Balance-H/Decomposition-for-BNs/tree/3a8e882a5b0c21d9238dc5550e0779eed327d962).
The original execution commit, complete raw trials, RNG states and environment lock were not recovered.
For the Python implementation use [v2.0.0](https://github.com/Balance-H/Decomposition-for-BNs/releases/tag/v2.0.0). Its seeded runs are **new experiments**. See [changes and reproduction limits](CHANGELOG.md).

## Run from the checkout root

Use a fresh Python 3.13 environment. The tested package versions are in `requirements.txt`.
All outputs stay under the selected directory. Tests and plotting are separate from learning and inference.

```sh
python -m pip install -r requirements.txt
python -m experiments.run prepare
python -m experiments.run all --smoke --out results/smoke
python -m experiments.run all --jobs 4 --out results/new
python -m experiments.plot results/new
```

`prepare` retrieves a SHA-256-pinned pgmpy 1.0.0 wheel from PyPI, reads only the 15 named network resources and checks each file. It does not install or execute the wheel. For offline use supply those files via `--data-dir PATH`, use a prepared `data/` directory, or use matching installed pgmpy examples. Only topology is read. See the [bnlearn repository](https://www.bnlearn.com/bnrepository/) for the original sources and citations, and [third-party notices](THIRD_PARTY.txt). Network files are excluded from v2.

Run an individual study by replacing `all` with the identifier below. [protocol.json](experiments/protocol.json) fixes the networks, counts and seed (3704481). Pass `--config my.json` and a separate output directory for changes. Figures 3 and 4 use 500, 1,000, 2,500, 5,000, 7,500 and 10,000 observations.

| Study | Design | Records |
| --- | --- | ---: |
| `fig2` | Child, Alarm, Hailfinder, Hepar2, Win95pts, Pigs. 150,000 observations per independent binary model, 100 paired fits per network, up to 9 workers | 600 |
| `fig3` | 10 binary networks × 6 sample sizes × 100 independent models. Gibbs estimates of KL, H and Bhattacharyya distance | 6,000 |
| `fig4` | ecoli70, magic-niab, magic-irri, arth150 × 6 sample sizes × 100 independent linear Gaussian models. KL, H, W₂ and covariance conditioning | 2,400 |
| `table2` | Pathfinder (109 nodes, 195 arcs). 1,000 observations, 100 random queries per dimension 2, 5, 10, 15, 20, 25, three paired methods | 600 |

Each study writes a manifest, append-only attempt journals, `raw.csv` and `summary.csv`. `size` is the query dimension for Table II and the sample size elsewhere. Seeds are decimal 64-bit integers, so read them as integers or strings. Figures and `table2.csv` are regenerated from raw tables alone. To resume, use the original command with `--resume` on the same checkout and environment. Successful trials are skipped. Errors remain visible and produce a nonzero status. Add `--retry-failed` to retry the **same seeds**, retaining earlier attempts. Use one writer per directory.

```sh
python -m experiments.run all --jobs 4 --out results/new --resume
python -m experiments.summary results/new/fig3
python -m unittest discover -s tests -v
```

## Model and timing conventions

* **Structure.** [tree.py](bn_decomp/tree.py) tests directed convexity on ancestral moral graphs, triangulates by MCS-M, builds a maximum-overlap clique tree, merges across non-convex separators and prunes leaves with neither unique query nor evidence nodes. Independent components (including those in arth150) are joined by empty separators.
* **Fitting.** [discrete.py](bn_decomp/discrete.py) and [gaussian.py](bn_decomp/gaussian.py) generate samples and fit complete families. Binary CPTs use two normalized independent uniform weights per parent assignment. State order is always 0, 1. Unobserved parent configurations have unidentified MLEs and use uniform rows. Gaussian intercepts and slopes use N(0, 0.1²), innovation **variance** uses its absolute value, and fitted variance divides residual sum of squares by n.
* **Reconstruction.** Root the clusters containing each variable at one that covers its full family. By running intersection each non-root occurrence has the same local parents as the adjoining separator toward that root. The corresponding fitted CPTs cancel on common complete data. The code checks this count identity before using one owner per family in accuracy experiments. Figure 2 explicitly fits all clusters and edge separators.
* **Figure 2.** [parallel.py](bn_decomp/parallel.py) schedules local jobs in balanced batches. Both arms use the same counting kernel and columns. Wall time includes fitting and parallel dispatch/assembly. Sampling, validation, tree construction, static grouping and worker startup are excluded. Order alternates and every assembled CPT must match the serial fit. The plotted ratio is global seconds divided by parallel seconds per trial.
* **Distances.** KL is estimate relative to truth in nats. H² = 1 − BC and BD = −ln BC. [metrics.py](bn_decomp/metrics.py) uses 2,048 independent chains per model initialized from exact forward samples and one full Gibbs scan. BC uses both models as an equal mixture. Negative Monte Carlo KL estimates and zeros are retained. Gaussian distances use Cholesky and SVD. Both rooted and squared H and W₂ are saved.
* **Table II.** [inference.py](bn_decomp/inference.py) retains incoming messages from pruned leaves, so a query uses the same fitted distribution throughout. [baselines.py](bn_decomp/baselines.py) implements [Wu's lossless separator allocation](https://cdn.aaai.org/FLAIRS/2007/FLAIRS07-030.pdf) and calibrated junction-tree belief propagation. [factor.py](bn_decomp/factor.py) aligns axes by name and streams all cells in query order. One model and dataset are shared per dimension. Each method is prepared once. Method initialization seconds are recorded separately, repeated on each row of the group. Query timing includes query planning and computing all probabilities. It excludes fitting, structure construction, initialization, reference computation and scoring. Order rotates. Mean RMSE averages the square root of each query's MSE. All three outputs are checked for normalization and agreement.
* **Scheduling.** `--jobs` parallelizes independent accuracy trials only. Timing studies run sequentially with single-threaded numerical libraries, apart from the explicit Figure 2 workers. Throughput and timing ratios depend on the host.

## New validation run

[Figure 2](results/reference/fig2.png) · [Figure 3](results/reference/fig3.png) · [Figure 4](results/reference/fig4.png) · [Table II](results/reference/table2.csv) · [Raw trials, summaries and manifests](results/reference)

The reference run used Windows, a Ryzen 7 5800H (8 physical cores, 16 logical processors) and Python 3.13.2. The computation code is at [c470125](https://github.com/Balance-H/Decomposition-for-BNs/commit/c470125e904cde62b6a41618968d612812ca341a). All 9,600 planned trials finished without reported failure. Published tables are exports. Use a fresh directory for reruns.

* In Figure 2, mean global/parallel time ratios in the order above were **0.954, 0.943, 1.004, 0.917, 0.881 and 0.919**. Every assembled CPT matched the serial result exactly. These measurements show no consistent acceleration on this host. The historical ratios in Table S.1 used a different implementation and hardware.
* Figure 3 retains 106 negative Monte Carlo KL estimates out of 6,000 trials. The underlying divergence is nonnegative. At n = 10,000, group mean KL ranged from 0.00075 to 0.03015 nats. Figure 4 mean W₂ at that sample size was 0.0278, 0.0266, 0.0328 and 0.0420 in network order.
* Across Table II's 600 queries, the largest absolute cell difference between the proposed method and either baseline was **1.28 × 10⁻¹⁴**. At dimension 2, mean query times were 4.74, 8.87 and 2.29 ms for decomposition, lossless and belief propagation, respectively. At dimension 25 they were 382.66, 427.18 and 422.75 ms. Compare methods within this run only. Shared blocked sum-product arithmetic, calibration and the timing boundaries differ from the historical notebooks.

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
