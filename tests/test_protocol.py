"""Check task identity, failure accounting and memory-bounded evaluation."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from bn_decomp.factor import Factor, blocks, evaluate
from experiments.run import CONFIG, STUDIES, read_rows, tasks


class ProtocolTests(unittest.TestCase):
    def test_protocol_and_seed_stability(self):
        cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
        seeds = set()
        for study, count in zip(STUDIES, (600, 6000, 2400, 600), strict=True):
            rows = list(tasks(study, cfg, False))
            self.assertEqual(len(rows), count)
            self.assertEqual(len({(r["network"], r["size"], r["rep"]) for r in rows}), count)
            self.assertEqual(list(tasks(study, cfg, True)), rows[:1])
            seeds.update(r["seed"] for r in rows)
        self.assertEqual(len(seeds), 9600)

    def test_interrupted_attempt_and_explicit_retry(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            task = dict(network="x", size=2, rep=0, seed=17)
            failure = dict(task, error="example")
            first = root / "attempt-0000.jsonl"
            first.write_text(json.dumps(failure) + "\n" + '{"interrupted":', encoding="utf-8")
            self.assertEqual(list(read_rows(root).values()), [failure])
            for i in (1, 2):
                path = root / f"attempt-{i:04d}.jsonl"
                path.write_text(json.dumps(task) + "\n", encoding="utf-8")
                if i == 1:
                    self.assertEqual(list(read_rows(root).values()), [task])
            with self.assertRaises(ValueError):
                read_rows(root)
            self.assertIn("example", first.read_text(encoding="utf-8"))

    def test_blocked_product_against_dense_sum(self):
        rng = np.random.default_rng(7)
        query = tuple(rng.permutation(list("abcdefghijklmno")))
        f = [Factor(("z", "s"), rng.random((2, 2)))]
        f += [Factor((v, "z", "s"), rng.random((2, 2, 2))) for v in query]
        f += [Factor((a, b, "z"), rng.random((2, 2, 2))) for a, b in ("ac", "kb", "dg")]
        dense = evaluate(f, query).values
        for width in (10, 12, 19):
            actual = np.concatenate([block.ravel() for block in blocks(f, query, width)])
            np.testing.assert_allclose(actual, dense.ravel(), rtol=1e-13, atol=0.)
