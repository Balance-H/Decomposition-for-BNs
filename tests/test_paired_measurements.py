"""Independent checks on the published, paired timing exports."""
from collections import Counter, defaultdict
import csv
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, median
import unittest


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results"


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def key(row):
    return row["network"], int(row["size"]), int(row["rep"])


class PairedMeasurements(unittest.TestCase):
    def test_published_pairs(self):
        cfg = json.loads((ROOT / "experiments" / "protocol.json").read_text(encoding="utf-8"))
        for study, methods in (("fig2", ("global", "local")),
                               ("table2", ("decom", "lossless", "bp"))):
            folder = DATA / "paired-v2.1.0" / study
            archive = DATA / "reference" / study
            meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
            old = json.loads((archive / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["graphs"], old["graphs"])
            self.assertEqual(meta["baseline"], "59d695228d9c1b00ed7d892453d632a0a84507f2")
            self.assertEqual(meta["version"], "2.1.0")
            if study == "fig2":
                self.assertEqual(meta["backend"], "c")
            self.assertEqual(meta["config"], cfg)
            self.assertFalse(meta["smoke"])
            reference = {key(r): r for r in read(archive / "raw.csv")}
            setup = {r["setup_id"]: r for r in read(folder / "setup.csv")}
            rows = read(folder / "raw.csv")
            self.assertEqual(len(rows), 600)
            self.assertEqual({key(r) for r in rows}, reference.keys())
            arms = [v + "_" + m for v in ("old", "new") for m in methods]
            groups = defaultdict(list)
            for r in rows:
                orig = reference[key(r)]
                self.assertEqual(r["seed"], orig["seed"])
                self.assertFalse(r.get("error"))
                self.assertEqual(setup[r["setup_id"]]["closed"], "True")
                groups[key(r)[:2]].append(r)
                for arm in arms:
                    elapsed = float(r[arm + "_s"])
                    self.assertTrue(isfinite(elapsed) and elapsed > 0)
                    if study == "fig2":
                        self.assertGreaterEqual(float(r[arm + "_wall_s"]), elapsed)
                    else:
                        self.assertTrue(isclose(float(r[arm + "_rmse"])**2, float(r[arm + "_mse"])))
                        self.assertTrue(isclose(float(r[arm + "_rmse"]), float(orig["decom_rmse"]),
                                                abs_tol=1e-13, rel_tol=1e-10))
                if study == "fig2":
                    for v in ("old", "new"):
                        ratio = float(r[v + "_global_s"]) / float(r[v + "_local_s"])
                        self.assertEqual(float(r[v + "_ratio"]), ratio)
                else:
                    self.assertEqual(r["query"], orig["query"])
                    self.assertEqual(r["model_seed"], orig["model_seed"])
                    self.assertLessEqual(float(r["max_abs_diff"]), 1e-11)

            summary = read(folder / "summary.csv")
            self.assertEqual(len(summary), 6 * len(arms))
            index = {(s["network"], s["size"], s["arm"]): s for s in summary}
            self.assertEqual(len(index), len(summary))
            for s in summary:
                arm = s["arm"]
                group = groups[s["network"], int(s["size"])]
                self.assertEqual(len(group), 100)
                self.assertEqual(int(s["completed"]), 100)
                self.assertEqual(int(s["unsuccessful"]), 0)
                counts = Counter(r["first"] for r in group)
                self.assertEqual(set(counts), set(arms))
                self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)
                times = [float(r[arm + "_s"]) for r in group]
                self.assertTrue(isclose(float(s["mean_s"]), mean(times)))
                self.assertTrue(isclose(float(s["median_s"]), median(times)))
                starts = {r["setup_id"] for r in group}
                prepare = sum(float(setup[k][arm + "_setup_s"]) for k in starts)
                self.assertTrue(isclose(float(s["setup_s"]), prepare))
                duration = arm + ("_wall_s" if study == "fig2" else "_s")
                total = prepare + sum(float(r[duration]) for r in group)
                self.assertTrue(isclose(float(s["total_s"]), total))
                self.assertTrue(isclose(float(s["amortized_s"]), total / 100))

                if arm.endswith("_local"):
                    ratios = [float(r[arm.split("_")[0] + "_ratio"]) for r in group]
                    self.assertTrue(isclose(float(s["mean_ratio"]), mean(ratios)))
                if arm.startswith("new_"):
                    old_arm = arm.replace("new_", "old_")
                    base = index[s["network"], s["size"], old_arm]
                    old_times = [float(r[old_arm + "_s"]) for r in group]
                    self.assertTrue(isclose(float(s["paired_speedup"]), sum(old_times) / sum(times)))
                    self.assertTrue(isclose(float(s["paired_total_speedup"]), float(base["total_s"]) / total))
