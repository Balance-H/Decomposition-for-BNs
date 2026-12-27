# Changes and historical reproduction

## v2.0.0

The Python entry points implement the settings in [the author manuscript, Sections III–V](https://arxiv.org/pdf/2607.04650). The following differences are from inspection of the public snapshot. They do not establish which code produced the published numbers. The journal typeset PDF and a complete historical run manifest were not available for independent comparison.

| Area | Frozen public code | Python v2 |
| --- | --- | --- |
| Figure 2 | R, manual paths, precomputed atom files and one sampled dataset per network. Five of six BIFs include nonbinary variables. The grouping creates at most six jobs here. | Binary random CPTs and a fresh sample per trial following Remark 1, computed trees, up to nine workers. Ratios are specific to this implementation. |
| Tree | A singleton or indivisible input could return an empty block. The supplied Pigs clusters cannot form a running-intersection tree. Their maximum overlap weight is 424 versus the required 427. The timing notebook does not reconstruct their joint. | Preserve complete blocks and isolated vertices. Test family coverage and running intersection. Pigs has 229 blocks and weight 427 in the validated input order. |
| Figure 3 | Requests pyagrum `klPQ` with truth first, skips exceptions, accepts only positive Bhattacharyya estimates. In a binary probe with pyagrum 2.0.1, KL was in bits and H was scaled by √2 relative to the manuscript. The original library build is unknown. | KL(estimate ‖ truth) in nats, normalized H, explicit Gibbs settings, per-trial seeds, error journal and no acceptance filter. |
| Figure 4 | Calls KL with truth first, seeds from the clock and delegates variance handling to an unpinned pgmpy. | Reports both directions. Generation follows pgmpy 1.0.0's variance convention. Regression uses the Gaussian MLE denominator n. Stable square roots and log terms replace raw determinants. |
| Table II | Stores mean squared error under RMSE labels. Local and lossless fitting enter query time, BP fitting is outside it. `non_spann_tree()` is absent from the published module. | Record both errors, separate preparation from query time, implement both baselines, rotate order, compare the same queries and validate every joint. |
| Inference | Local refitting after pruning, inferred state domains and a 10⁻¹² floor on separators can change the target. | Fixed fitted model, explicit states, labeled axes, support-aware division, exact factor cancellation and blocked evaluation. Impossible evidence raises an error. |

## paper-2026

Use a separate checkout for the historical code.

```sh
git worktree add --detach ../paper-2026 paper-2026
git -C ../paper-2026 rev-parse HEAD
```

The expected commit is `3a8e882a5b0c21d9238dc5550e0779eed327d962`. The notebooks are unmodified in that snapshot. Their outputs do not contain the trial records. Missing seeds and versions prevent bitwise reproduction. The original README and manuscript report two Intel Xeon Silver 4215R processors and 128 GiB RAM.

* `Figure-2.ipynb` has R 4.4.2 metadata. It imports bnlearn, parallel, jsonlite and ggplot2. Point its two directory variables to the snapshot's `bif_file` and `atom` in a disposable copy.
* `Figure-3.ipynb`, `Figure-4.ipynb` and `Table-2.ipynb` have Python 3.13.2 metadata. Imports include Jupyter, NumPy, SciPy, pandas, NetworkX, pgmpy, pyagrum, pysnooper and opt_einsum. The metadata is not an environment lock. Figure 3 writes BIFs and a CSV in its working directory and can retry indefinitely. The lossless path of Table II is incomplete at this SHA.
* The snapshot is the compatibility route for notebook file names, the historical API and the original README. New runs have distinct schemas and output directories. Keep archival data separate. [Third-party notices](THIRD_PARTY.txt) accompany the snapshot release.
