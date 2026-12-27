"""Run the paper configurations. One writer per output directory."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import lru_cache
from itertools import groupby
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from time import perf_counter

# In a benchmark process the outer pool owns parallelism.
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import networkx as nx
import numpy as np
from threadpoolctl import threadpool_limits

from bn_decomp import __version__
from bn_decomp.data import load_graph
from bn_decomp.discrete import (binary_data, fit_plan, local_plan, merge,
                                random_model, sample)
from bn_decomp.parallel import ParallelMLE, serial_plan, _counter
from bn_decomp.tree import build_tree

CONFIG = Path(__file__).with_name("protocol.json")
STUDIES = ("fig2", "fig3", "fig4", "table2")


def tasks(study, cfg, smoke):
    spec = cfg[study]
    networks = spec["networks"][:1] if smoke else spec["networks"]
    sizes = spec.get("dimensions", [spec["n"]] if "n" in spec else cfg["sample_sizes"])
    if smoke:
        sizes = sizes[:1]
    for ni, network in enumerate(networks):
        for size in sizes:
            for i in range(1 if smoke else cfg["repetitions"]):
                key = (cfg["seed"], STUDIES.index(study), ni, size)
                seed = int(np.random.SeedSequence((*key, i)).generate_state(1, dtype=np.uint64)[0])
                yield dict(network=network, size=size, rep=i, seed=seed)


@lru_cache(maxsize=2)
def setup(name, data_dir):
    graph = load_graph(name, data_dir)
    tree = build_tree(graph)
    return graph, tree


def timed(func, *args):
    start = perf_counter()
    value = func(*args)
    return perf_counter() - start, value


def fit_trials(todo):
    for name, items in groupby(todo, lambda row: row[1]["network"]):
        rows = list(items)
        _, _, spec, data_dir, _ = rows[0]
        try:
            graph, tree = setup(name, data_dir)
            plan = local_plan(graph, tree, cancel=False)
            pair = serial_plan(plan[0]), ParallelMLE(plan, spec["workers"])
        except Exception as exc:
            for row in rows:
                yield dict(**row[1], error=f"{type(exc).__name__}: {exc}")
            continue
        with pair[0], pair[1]:
            for row in rows:
                yield trial(row, pair)


def fig2(task, graph, rng, engines):
    serial, engine = engines
    data = binary_data(sample(random_model(graph, rng), task["size"], rng), graph)
    if task["rep"] % 2:
        local_s, local = timed(engine._fit_validated, data)
        global_s, direct = timed(serial._fit_validated, data)
    else:
        global_s, direct = timed(serial._fit_validated, data)
        local_s, local = timed(engine._fit_validated, data)
    for v, (pa, table) in direct.items():
        if local[v][0] != pa or not np.array_equal(local[v][1], table):
            raise ArithmeticError(f"unequal local/global MLE at {v}")
    return dict(global_s=global_s, local_s=local_s, ratio=global_s/local_s,
                workers=engine.workers)


@lru_cache(maxsize=1)
def discrete_plan(name, data_dir):
    return local_plan(*setup(name, data_dir))


def trial(args, engines=None):
    study, task, spec, data_dir, master = args
    try:
        graph, tree = setup(task["network"], data_dir)
        rng = np.random.default_rng(task["seed"])
        n = task["size"]
        if study == "fig2":
            values = fig2(task, graph, rng, engines)
        elif study == "fig3":
            from bn_decomp.metrics import discrete_metrics
            truth = random_model(graph, rng)
            data = sample(truth, n, rng)
            full, groups, _ = discrete_plan(task["network"], data_dir)
            learned = merge(full, (fit_plan(group, data) for group in groups))
            values = discrete_metrics(truth, learned, rng, spec["draws"], spec["sweeps"])
        elif study == "fig4":
            from bn_decomp.gaussian import trial as gaussian_trial
            values = gaussian_trial(graph, tree, n, rng)
        else:
            from .table import compare
            values = compare(graph, tree, spec, master, task, rng)
        row = dict(**task, **values)
        json.dumps(row, allow_nan=False)
        return row
    except Exception as exc:
        return dict(**task, error=f"{type(exc).__name__}: {exc}")


def read_rows(folder):
    rows = {}
    for f in sorted(folder.glob("attempt-*.jsonl")):
        with f.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.endswith("\n"):  # interrupted final append stays archived
                    break
                row = json.loads(line)
                key = row["network"], row["size"], row["rep"]
                if key in rows and "error" not in rows[key]:
                    raise ValueError(f"duplicate completed trial {key}")
                rows[key] = row
    return rows


def run(study, cfg, args):
    folder = args.out / study
    folder.mkdir(exist_ok=True, parents=True)
    manifest = folder / "manifest.json"
    jobs = args.jobs if study in ("fig3", "fig4") else 1
    planned = list(tasks(study, cfg, args.smoke))
    graphs = {}
    for name in dict.fromkeys(t["network"] for t in planned):
        graph = load_graph(name, args.data_dir)
        ordered = json.dumps([list(graph), list(graph.edges)]).encode()
        graphs[name] = sha256(ordered).hexdigest()
    meta = dict(version=__version__, study=study, config=cfg, smoke=args.smoke,
                expected=len(planned), jobs=jobs, graphs=graphs,
                python=platform.python_version(), system=platform.system(),
                cpu=platform.processor(), logical_cpus=os.cpu_count(),
                packages={p: version(p) for p in ("numpy", "networkx", "scipy", "threadpoolctl")})
    if study == "fig2":
        meta["backend"] = "c" if _counter() else "numpy"
    if (folder / "raw.csv").exists() and not any(folder.glob("attempt-*.jsonl")):
        raise ValueError(f"cannot resume exported tables without journals, choose a new --out: {folder}")
    if manifest.exists():
        if not args.resume or json.loads(manifest.read_text(encoding="utf-8")) != meta:
            raise ValueError(f"use a fresh output directory or --resume with matching settings: {folder}")
    else:
        with manifest.open("x", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
    rows = read_rows(folder)
    todo = []
    for task in planned:
        key = task["network"], task["size"], task["rep"]
        if key not in rows or ("error" in rows[key] and args.retry_failed):
            todo.append((study, task, cfg[study], args.data_dir, cfg["seed"]))
    print(f"{study}: {len(todo)} pending / {len(planned)}", flush=True)
    if todo:
        journal = folder / f"attempt-{len(list(folder.glob('attempt-*.jsonl'))):04d}.jsonl"
        pool = ProcessPoolExecutor(jobs) if jobs > 1 else nullcontext()
        with journal.open("x", encoding="utf-8") as f, pool as workers:
            results = (fit_trials(todo) if study == "fig2" else
                       workers.map(trial, todo, chunksize=5) if workers else map(trial, todo))
            for i, row in enumerate(results, 1):
                f.write(json.dumps(row, allow_nan=False) + "\n")
                f.flush()
                if "error" in row or i % 100 == 0 or i == len(todo):
                    print(study, i, row["network"], row["size"], row.get("error", ""), flush=True)
    from .summary import summarize
    return summarize(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=(*STUDIES, "all", "prepare"))
    parser.add_argument("--out", type=Path, default=Path("results/new"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--jobs", type=int, default=1, help="independent Fig. 3/4 trials only")
    parser.add_argument("--smoke", action="store_true", help="one trial of first group")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    if args.study == "prepare":
        from bn_decomp.data import prepare_data
        prepare_data(args.data_dir or Path("data"))
        return
    if not 1 <= args.jobs <= 9 or (args.retry_failed and not args.resume):
        parser.error("use 1..9 jobs and specify --resume when retrying failed trials")
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    studies = STUDIES if args.study == "all" else [args.study]
    with threadpool_limits(limits=1):
        success = [run(study, cfg, args) for study in studies]
    if not all(success):
        raise SystemExit("incomplete or failed trials, see journals")


if __name__ == "__main__":
    main()
