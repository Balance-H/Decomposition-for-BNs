"""Summarize matched v2 timings. Count each setup used by successful trials once."""

from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from .summary import save


def _read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _plan(meta):
    cfg = meta.get("config")
    study = meta["study"]
    if not isinstance(cfg, dict) or study not in cfg:
        cfg = json.loads(Path(__file__).with_name("protocol.json").read_text(encoding="utf-8"))
    spec = cfg[study]
    sizes = [spec["n"]] if study == "fig2" else spec["dimensions"]
    groups = [(net, n) for net in spec["networks"] for n in sizes]
    if meta["smoke"]:
        groups = groups[:1]
    count, remainder = divmod(meta["expected"], len(groups))
    if remainder or count <= 0:
        raise ValueError("unbalanced paired trial plan")
    return groups, count


def _numbers(rows, field):
    values = np.array([float(row[field]) for row in rows])
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError(f"invalid measurement in {field}")
    return values


def _statistics(arm, ok, starts, learning):
    fit = _numbers(ok, arm + "_s")
    active = _numbers(ok, arm + "_wall_s") if learning else fit
    setup = float(_numbers(starts, arm + "_setup_s").sum())
    total = setup + active.sum()
    return dict(
        setup_s=setup, mean_s=fit.mean(), median_s=np.median(fit), sd_s=fit.std(),
        q05_s=np.quantile(fit, .05), q95_s=np.quantile(fit, .95), sum_s=fit.sum(),
        wall_sum_s=active.sum() if learning else "", total_s=total, amortized_s=total / len(ok),
        mean_rmse="" if learning else _numbers(ok, arm + "_rmse").mean(),
        mean_mse="" if learning else _numbers(ok, arm + "_mse").mean(),
        mean_ratio=(_numbers(ok, arm.split("_")[0] + "_ratio").mean()
                    if arm.endswith("_local") else ""),
    )


def summarize(folder: Path):
    """Use the latest raw outcome per task, never unpaired or failed timings.

    mean_ratio is the mean of individual global/local ratios on local rows.
    New rows compare the same method across versions using ratios of sums.
    For Figure 2 wall time includes fitting, so do not add fit time again.
    """
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    methods = {"fig2": ("global", "local"), "table2": ("decom", "lossless", "bp")}[meta["study"]]
    learning = meta["study"] == "fig2"
    plan, expected = _plan(meta)
    groups = defaultdict(dict)
    for row in _read(folder / "raw.csv"):
        key = (row["network"], int(row["size"]))
        rep = int(row["rep"])
        if key not in plan or not 0 <= rep < expected or rep in groups[key]:
            raise ValueError(f"unexpected or duplicate paired trial {key}, rep {rep}")
        groups[key][rep] = row

    setups = {}
    for row in _read(folder / "setup.csv"):
        sid = row["setup_id"]
        if not sid or sid in setups:
            raise ValueError(f"missing or duplicate setup ID {sid!r}")
        setups[sid] = row

    summary = []
    failed = pending = 0
    for net, size in plan:
        trials = groups[net, size]
        ok = [row for row in trials.values() if not row.get("error")]
        errors, missing = len(trials) - len(ok), expected - len(trials)
        failed += errors
        pending += missing
        starts = []
        for sid in sorted({r["setup_id"] for r in ok}):
            setup = setups.get(sid)
            if (not setup or setup.get("error") or setup.get("network", net) != net
                    or int(setup.get("size", size)) != size):
                raise ValueError(f"missing or inconsistent setup {sid!r} for {net}, {size}")
            starts.append(setup)

        stats = {}
        for version in ("old", "new"):
            for method in methods:
                arm = f"{version}_{method}"
                result = dict(network=net, size=size, arm=arm, completed=len(ok), failed=errors,
                              pending=missing, unsuccessful=errors + missing, expected=expected,
                              setup_count=len(starts))
                if ok:
                    result.update(_statistics(arm, ok, starts, learning))
                else:
                    result.update(dict.fromkeys((
                        "setup_s", "mean_s", "median_s", "sd_s", "q05_s", "q95_s", "sum_s",
                        "wall_sum_s", "total_s", "amortized_s", "mean_rmse", "mean_mse", "mean_ratio"
                    ), ""))
                for field, key in (("paired_speedup", "sum_s"), ("paired_total_speedup", "total_s")):
                    result[field] = (stats[f"old_{method}"][key] / result[key]
                                     if version == "new" and ok and result[key] and stats[f"old_{method}"][key] != "" else "")
                if learning and any(s.get("closed") == "False" for s in starts):
                    # A killed worker pool has no observable shutdown time.
                    for field in ("setup_s", "total_s", "amortized_s", "paired_total_speedup"):
                        result[field] = ""
                stats[arm] = result
                summary.append(result)

    save(folder / "summary.csv", summary)
    planned = meta["expected"]
    print(f"{folder}: {planned-failed-pending}/{planned} paired trials successful, "
          f"{failed} failed, {pending} pending, {failed+pending} unsuccessful")
    return failed == pending == 0


if __name__ == "__main__":
    import sys

    for source in sys.argv[1:]:
        summarize(Path(source))
