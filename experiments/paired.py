"""Remeasure v2.0.0 from its fixed Git commit alongside this checkout."""
import argparse
import csv
from contextlib import contextmanager
from hashlib import sha256
from importlib import import_module, util
from importlib.metadata import version
from io import BytesIO
from itertools import groupby
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from .run import CONFIG, tasks, read_rows, threadpool_limits
from .summary import save
from .paired_fit import FitGroup
from .paired_table import TableGroup
from bn_decomp import __version__
from bn_decomp.data import load_graph
from bn_decomp.parallel import _counter
from bn_decomp.build_counts import LIBRARY

BASE = "59d695228d9c1b00ed7d892453d632a0a84507f2"
ROOT = CONFIG.parent.parent


@contextmanager
def previous(folder):
    """Load the actual pinned sources, with their own relative imports."""
    raw = subprocess.check_output(
        ["git", "archive", "--format=zip", BASE, "bn_decomp"], cwd=ROOT)
    name = "_bn_decomp_200"
    with TemporaryDirectory(dir=folder) as tmp:
        with ZipFile(BytesIO(raw)) as archive:
            for path in archive.namelist():
                if path.startswith("bn_decomp/") and path.endswith(".py"):
                    archive.extract(path, tmp)
        path = Path(tmp) / "bn_decomp" / "__init__.py"
        spec = util.spec_from_file_location(name, path)
        package = util.module_from_spec(spec)
        sys.modules[name] = package
        try:
            spec.loader.exec_module(package)
            for part in ("discrete", "parallel", "tree", "factor", "inference", "baselines"):
                import_module(f"{name}.{part}")
            yield package
        finally:
            for key in list(sys.modules):
                if key == name or key.startswith(name + "."):
                    del sys.modules[key]


def fingerprint(study):
    paths = [*sorted((ROOT / "bn_decomp").glob("*.py")), CONFIG, Path(__file__),
             CONFIG.with_name("run.py"), CONFIG.with_name("paired_fit.py" if study == "fig2" else "paired_table.py")]
    digest = sha256()
    for path in paths:
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def record(f, row):
    f.write(json.dumps(row, allow_nan=False) + "\n")
    f.flush()


def export(folder):
    from .paired_summary import summarize
    rows = read_rows(folder)
    setups = {}
    for path in sorted(folder.glob("setup-*.jsonl")):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.endswith("\n"):
                    row = json.loads(line)
                    setups[row["setup_id"]] = row
    save(folder / "raw.csv", list(rows.values()))
    save(folder / "setup.csv", list(setups.values()))
    return summarize(folder)


def benchmark(study, args, old):
    from threadpoolctl import threadpool_info
    folder = args.out / study
    folder.mkdir(exist_ok=True, parents=True)
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    planned = list(tasks(study, cfg, args.smoke))
    spec = cfg[study]
    historical = ROOT / "results" / "reference" / study
    original = json.loads((historical / "manifest.json").read_text(encoding="utf-8"))
    with (historical / "raw.csv").open(encoding="utf-8", newline="") as f:
        ref = {(r["network"], int(r["size"]), int(r["rep"])): r for r in csv.DictReader(f)}
    graphs = {}
    for name in dict.fromkeys(t["network"] for t in planned):
        g = load_graph(name, args.data_dir)
        signature = sha256(json.dumps([list(g), list(g.edges)]).encode()).hexdigest()
        if signature != original["graphs"][name]:
            raise ValueError("network or ordering differs from v2.0.0")
        graphs[name] = g

    def key(t):
        return t["network"], t["size"], t["rep"]

    if cfg != original["config"] or any(int(ref[key(t)]["seed"]) != t["seed"] for t in planned):
        raise ValueError("protocol or seeds differ from v2.0.0")
    meta = dict(study=study, version=__version__, baseline=BASE, config=cfg,
                source=fingerprint(study), expected=len(planned), smoke=args.smoke,
                python=platform.python_version(), system=platform.system(), cpu=platform.processor(),
                logical_cpus=os.cpu_count(), graphs={k: original["graphs"][k] for k in graphs},
                packages={p: version(p) for p in ("numpy", "networkx", "scipy", "threadpoolctl")},
                blas=[{k: d[k] for k in ("internal_api", "num_threads", "version")}
                      for d in threadpool_info() if d["user_api"] == "blas"])
    if study == "fig2":
        meta["backend"] = "c" if _counter() else "numpy"
        if meta["backend"] == "c":
            meta["kernel_sha256"] = sha256(LIBRARY.read_bytes()).hexdigest()
    path = folder / "manifest.json"
    if path.exists():
        if not args.resume or json.loads(path.read_text(encoding="utf-8")) != meta:
            raise ValueError("choose a fresh --out or resume with the original configuration and binaries")
        if (folder / "raw.csv").exists() and not any(folder.glob("attempt-*.jsonl")):
            raise ValueError("exported reference results cannot be resumed")
    else:
        with path.open("x", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
    rows = read_rows(folder)
    pending = [t for t in planned if key(t) not in rows or
               ("error" in rows[key(t)] and args.retry_failed)]
    print(study, len(pending), "pending of", len(planned), flush=True)
    if not pending:
        return export(folder)
    attempt = len(list(folder.glob("attempt-*.jsonl")))
    with ((folder / f"attempt-{attempt:04d}.jsonl").open("x", encoding="utf-8") as out,
          (folder / f"setup-{attempt:04d}.jsonl").open("x", encoding="utf-8") as setup):
        for (name, size), group in groupby(pending, lambda t: key(t)[:2]):
            identity = dict(setup_id=f"{attempt}-{name}-{size}", network=name, size=size)
            try:
                runner = (FitGroup(graphs[name], spec, old) if study == "fig2" else
                          TableGroup(graphs[name], spec, cfg["seed"], size, old))
            except Exception as exc:
                record(setup, dict(**identity, error=f"{type(exc).__name__}: {exc}", closed=False))
                for task in group:
                    record(out, dict(**task, setup_id=identity["setup_id"],
                                     error=f"setup {type(exc).__name__}: {exc}"))
                print("failed setup", identity, exc, flush=True)
                continue
            record(setup, dict(**identity, **runner.setup, closed=False))
            try:
                for task in group:
                    item = dict(**task, setup_id=identity["setup_id"])
                    try:
                        values = runner.run(task)
                        if study == "table2":
                            expected = ref[key(task)]
                            if (values["query"] != expected["query"]
                                    or values["model_seed"] != int(expected["model_seed"])):
                                raise ArithmeticError("v2.0.0 model/query mismatch")
                        json.dumps(values, allow_nan=False)
                        item.update(values)
                    except Exception as exc:
                        item["error"] = f"{type(exc).__name__}: {exc}"
                    record(out, item)
                    if "error" in item or (task["rep"]+1) % 20 == 0 or args.smoke:
                        print(study, name, size, task["rep"]+1, item.get("error", ""), flush=True)
            finally:
                if study == "fig2":
                    runner.close()
                record(setup, dict(**identity, **runner.setup, closed=True))
    return export(folder)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", choices=["fig2", "table2", "all"])
    p.add_argument("--out", type=Path, default=Path("results/paired"))
    p.add_argument("--data-dir", type=Path)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--retry-failed", action="store_true")
    args = p.parse_args()
    if args.retry_failed and not args.resume:
        p.error("--retry-failed needs --resume")
    args.out.mkdir(exist_ok=True, parents=True)
    studies = ["fig2", "table2"] if args.study == "all" else [args.study]
    with previous(args.out) as old, threadpool_limits(limits=1):
        success = [benchmark(study, args, old) for study in studies]
    if not all(success):
        raise SystemExit("failed or missing trials, see journals")


if __name__ == "__main__":
    main()
