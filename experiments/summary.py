"""Create raw and descriptive CSV tables from append-only trial journals."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np


def save(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def summarize(folder):
    from .run import read_rows
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    raw = list(read_rows(folder).values())
    groups = defaultdict(list)
    for row in raw:
        groups[row["network"], row["size"]].append(row)
    stats = []
    for (network, size), rows in groups.items():
        ok = [row for row in rows if "error" not in row]
        counts = dict(network=network, size=size, completed=len(ok), failed=len(rows)-len(ok))
        if not ok:
            stats.append(counts)
            continue
        for k, v in ok[0].items():
            if (k in ("size", "rep", "seed", "model_seed") or k.endswith("_init_s")
                    or not isinstance(v, (int, float))):
                continue
            a = np.array([row[k] for row in ok], dtype=float)
            stats.append(dict(**counts, metric=k, mean=a.mean(), sd=a.std(),
                              minimum=a.min(), q05=np.quantile(a, 0.05),
                              median=np.median(a), q95=np.quantile(a, 0.95), maximum=a.max()))
    save(folder / "raw.csv", raw)
    save(folder / "summary.csv", stats)
    failed = sum("error" in row for row in raw)
    print(f"{folder}: {len(raw)-failed}/{manifest['expected']} successful, {failed} failed")
    return not failed and len(raw) == manifest["expected"]


if __name__ == "__main__":
    for source in sys.argv[1:]:
        summarize(Path(source))
