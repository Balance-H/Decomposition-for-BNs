"""Audit published v2 trial keys and scores independently from the runner."""
from collections import Counter, defaultdict
import csv
import json
from math import expm1, isclose, isfinite
from pathlib import Path
from statistics import mean
import unittest


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "reference"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


class ReferenceTests(unittest.TestCase):
    def test_published_trials(self):
        config = json.loads((ROOT / "experiments" / "protocol.json").read_text())
        seeds = set()
        for study, count in (("fig2", 600), ("fig3", 6000), ("fig4", 2400), ("table2", 600)):
            folder = RESULTS / study
            meta = json.loads((folder / "manifest.json").read_text())
            self.assertFalse(meta["smoke"])
            self.assertEqual(meta["config"], config)
            rows = read_csv(folder / "raw.csv")
            self.assertEqual(len(rows), count)
            groups = defaultdict(list)
            for row in rows:
                self.assertFalse(row.get("error"))
                self.assertIn(row["network"], config[study]["networks"])
                seeds.add(int(row["seed"]))
                n = int(row["size"])
                groups[row["network"], n].append(row)
                if study == "fig2":
                    self.assertEqual(n, 150000)
                    self.assertTrue(1 <= int(row["workers"]) <= 9)
                    self.assertEqual(float(row["ratio"]), float(row["global_s"]) / float(row["local_s"]))
                elif study == "table2":
                    self.assertIn(n, config["table2"]["dimensions"])
                    self.assertEqual(len(set(row["query"].split())), n)
                    self.assertLess(float(row["max_abs_diff"]), 1e-11)
                    for method in ("decom", "lossless", "bp"):
                        rmse = float(row[method + "_rmse"])
                        self.assertTrue(isclose(rmse**2, float(row[method + "_mse"])))
                        self.assertTrue(isclose(rmse, float(row["decom_rmse"]), abs_tol=1e-13))
                else:
                    self.assertIn(n, config["sample_sizes"])
                    h2 = float(row["hellinger2"])
                    self.assertTrue(isfinite(float(row["kl"])) and 0 <= h2 <= 1)
                    self.assertTrue(isclose(float(row["hellinger"])**2, h2))
                    if study == "fig3":
                        self.assertTrue(isclose(-expm1(-float(row["bhattacharyya"])), h2))
                    else:
                        self.assertTrue(isclose(float(row["wasserstein"])**2, float(row["wasserstein2"])))
            for group in groups.values():
                self.assertEqual(sorted(int(row["rep"]) for row in group), list(range(100)))
                if study == "table2":
                    self.assertEqual(len({r["model_seed"] for r in group}), 1)
                    self.assertEqual(sorted(Counter(r["first"] for r in group).values()), [33, 33, 34])
            for stat in read_csv(folder / "summary.csv"):
                group = groups[stat["network"], int(stat["size"])]
                self.assertEqual((stat["completed"], stat["failed"]), ("100", "0"))
                self.assertTrue(isclose(mean(float(r[stat["metric"]]) for r in group), float(stat["mean"])))
        self.assertEqual(len(seeds), 9600)
