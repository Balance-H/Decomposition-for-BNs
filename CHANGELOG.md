# Changes and historical reproduction

## v2.1.0

### Parallel binary MLE

* Profiling found that the v2.0.0 threads shared the original columns, with no process serialization. Starting a fresh pool took about 4–6 ms per trial. For Hepar2 the largest batch had 109 column reads per row versus 22–23 in the others. One diagnostic serial Pigs fit spent about 302 ms on encoding, 413 ms on converting indices to platform-sized integers, 251 ms on counting and 30 ms on normalization. The parallel plan for its 229 clusters and 228 edge separators requested 1,295 family fits.
* [The scheduler](bn_decomp/parallel.py) reuses a pool per network. It schedules complete families across clusters in decreasing scope width, assigning each to the lightest batch. Its inputs are shared read-only column views. All 441 Pigs families are counted once. Summing integer counts over missing parent axes recovers every distinct local and separator table before normalization. Equal scopes can reuse a table without changing multiplicity. This requires common, complete observations. It measures shared-memory learning, with no communication between separate machines.
* [The optional kernel](bn_decomp/counts.c) accumulates counts directly from binary columns, keeping child state last. It removes per-row index arrays. Both new arms use this same kernel and batch normalization. The default NumPy backend uses the same schedule and projections. Short trials tested four, six and nine workers. On Pigs with nine workers, three NumPy fits took 300–384 ms each versus 22–26 ms with the C kernel. The formal speedups apply to the compiled configuration. Cross-version gains combine scheduling, reduced work and kernel changes. Within-version serial/parallel ratios isolate the comparison with that version's own serial estimator.
* All complete tables are checked against the old direct MLE on every paired trial. Additional induced scopes are compared against the old estimator on their actual parent subsets. Unobserved parent rows still use probabilities (½, ½).

### Local inference

* A diagnostic of 90 short queries in v2.0.0 attributed 0.547 s to elimination and 0.279 s to pruning within 0.883 s of profiled time. These are diagnostic measurements, separate from the formal run.
* [The compiled tree](bn_decomp/calibrated.py) stores query-independent, model-specific beliefs, downward conditionals and edge cut masks. A query keeps edges with a required variable exclusive to each side, including observed variables. Its highest remaining bag supplies the marginal. Projection removes irrelevant variables before message passing. No test query is computed at initialization. Treat a fitted engine as fixed and build another for new parameters. Impossible observations raise errors. Zero separator support remains zero.
* Trees with any bag over 18 variables or more than 2²⁰ total belief cells retain the factored inference path. [Blocked output](bn_decomp/factor.py) splits the remaining axes after prefix assignments. A shared query hub can become a retained batch axis. This improvement applies to all three methods. Every query still enumerates the full joint, including all 33,554,432 entries at dimension 25. Output size and memory bandwidth limit gains.
* The accuracy studies continue to use the existing [binary](bn_decomp/discrete.py) and [Gaussian](bn_decomp/gaussian.py) estimators and [distance functions](bn_decomp/metrics.py). The simulation and estimation paths in Figures 3 and 4 are unchanged. Repeating trial 0 for all 60 binary and 24 Gaussian network and sample-size combinations reproduced the archived metric values exactly. The remaining accuracy trials were not rerun.

### Reading the timing tables

Windows, AMD Ryzen 7 5800H, eight physical cores and 16 logical processors. Python 3.13.2, NumPy 2.2.6, NetworkX 3.2.1, SciPy 1.15.2 and OpenBLAS 0.3.29 with one numerical library thread. The optional C kernel used MinGW-w64 GCC 14.2.0 with `-O3 -std=c99 -shared`. The results describe this host.

[The paired runner](experiments/paired.py) reads the prior package from commit `59d695228d9c1b00ed7d892453d632a0a84507f2`, verifies protocol, graph ordering and trial seeds, then remeasures it. Trial IDs, model seeds and ordered queries are checked against the [v2.0.0 export](results/reference). Seeds are 64-bit integers. Each study has its own manifest, per-trial raw table, one preparation row per group and summary in seconds.

* Figure 2 alternates serial and parallel order and swaps versions every two trials. The fit timer includes dispatch, table construction and assembly. Full task time starts from a DAG and samples. It includes the relevant plan, tree, validation, pool lifecycle and all fits. The same validation charge applies to every method. v2.0.0 opens and closes workers each trial. v2.1.0 does so once per network.
* Table II measures graph construction of each method's tree, fitting and engine initialization independently, once per dimension. The six fitted engines use the same data and a balanced rotation. The paired query timer sums active times of creating, consuming and exhausting each stream, including query-specific planning. The regular study entry point retains the v2.0.0 query timing convention. Use the paired runner for complete cost comparisons. Streams are interleaved at identical block boundaries, up to 2¹⁹ cells per block. It checks mass, zero support and cellwise agreement for every method. RMSE is computed per query before averaging.
* `mean_s` is mean fit or prepared query time. `total_s` includes setup once plus all active tasks for that group, and `amortized_s` divides the total by the completed count. This is component time for the full workload, excluding input simulation, benchmark orchestration, generating reference answers, verification, scoring and file I/O. `mean_ratio` averages individual serial/parallel ratios. `paired_speedup` and `paired_total_speedup` divide old time sums by new time sums for the same method.
* Both paired studies completed 600 of 600 trials without failures. Figure 2 matched every complete and projected CPT exactly. Across Table II, the maximum absolute difference between any fitted probabilities in a cell was 1.28 × 10⁻¹⁴. All supports agreed.

#### Figure 2 · 100 fits per network

Each ratio averages the 100 individual serial-to-parallel time ratios. Group totals in seconds include setup and input validation. These results use nine workers and the optional C kernel in v2.1.0.

| Network | v2.0 ratio | v2.1 ratio | v2.0 serial s | v2.0 parallel s | v2.1 serial s | v2.1 parallel s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Child | 1.013 | 1.983 | 3.872 | 4.426 | 0.756 | 0.478 |
| Alarm | 0.995 | 2.467 | 7.024 | 7.656 | 1.259 | 0.715 |
| Hailfinder | 0.978 | 2.988 | 10.958 | 11.900 | 1.974 | 0.991 |
| Hepar2 | 0.944 | 3.820 | 14.004 | 15.437 | 2.968 | 1.204 |
| Win95pts | 0.982 | 3.379 | 15.294 | 16.211 | 2.831 | 1.318 |
| Pigs | 0.871 | 3.800 | 84.304 | 97.273 | 14.092 | 6.662 |

#### Table II · 100 Pathfinder queries per dimension

Each entry lists **preparation in ms / mean prepared query in ms / total in seconds**. Totals charge preparation once for all 100 queries. The v2.0.0 column uses this paired rerun. See [setup](results/paired-v2.1.0/table2/setup.csv) for separate tree, fit and initialization times and [summary](results/paired-v2.1.0/table2/summary.csv) for dispersion and all six version and method combinations.

| Axes | v2.0 local | v2.1 local | v2.1 lossless | v2.1 BP |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 269.3 / 5.00 / 0.769 | 228.3 / 0.67 / 0.295 | 238.2 / 9.23 / 1.161 | 202.4 / 2.45 / 0.447 |
| 5 | 246.8 / 5.83 / 0.830 | 288.7 / 1.54 / 0.443 | 181.0 / 10.33 / 1.214 | 182.8 / 3.64 / 0.547 |
| 10 | 186.6 / 6.23 / 0.809 | 222.9 / 1.82 / 0.404 | 148.4 / 9.79 / 1.128 | 202.9 / 4.84 / 0.687 |
| 15 | 253.5 / 8.64 / 1.118 | 336.9 / 4.66 / 0.802 | 255.1 / 11.88 / 1.443 | 144.6 / 7.22 / 0.866 |
| 20 | 269.0 / 18.43 / 2.112 | 250.7 / 8.24 / 1.075 | 231.3 / 14.42 / 1.673 | 204.6 / 11.04 / 1.309 |
| 25 | 249.2 / 343.64 / 34.613 | 247.7 / 139.68 / 14.216 | 183.4 / 163.75 / 16.558 | 173.2 / 158.61 / 16.034 |

#### How often was a prepared query faster?

Counts are paired wins for v2.1 local out of 100 queries. They include all queries, including slow cases. Medians are milliseconds per prepared query.

| Axes | vs v2.0 local | vs v2.1 BP | vs v2.1 lossless | v2.0 local median | v2.1 local median | v2.1 BP median |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 99 | 94 | 100 | 4.54 | 0.38 | 2.26 |
| 5 | 94 | 90 | 100 | 6.01 | 0.80 | 3.43 |
| 10 | 95 | 91 | 100 | 6.05 | 1.31 | 4.39 |
| 15 | 88 | 82 | 95 | 8.59 | 3.91 | 7.33 |
| 20 | 86 | 79 | 95 | 12.97 | 7.23 | 10.77 |
| 25 | 67 | 68 | 84 | 153.27 | 143.09 | 145.04 |

Across 600 queries, total local time fell from 40.25 s to 17.24 s, including 1.47 s and 1.58 s of preparation respectively. The new BP and lossless totals were 19.89 s and 23.18 s. BP prepared faster than local inference in all six groups, so a short sequence may favor BP. Each preparation was measured once per group.

At dimension 25 the local versus BP median gap was only about 2 ms. A 1.79 s BP query (zero-based repeat 72) contributes materially to its mean. The local method was faster than BP on 68 of 100 queries in that group. The same large output must be read in all cases.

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
