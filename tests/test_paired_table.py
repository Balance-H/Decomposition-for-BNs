"""Small deterministic checks of pairing and accounting, without a second checkout."""

import json
import unittest
from unittest.mock import patch

import networkx as nx
import numpy as np

import bn_decomp
from bn_decomp import discrete
from experiments import paired_table as paired


class PairedTableTests(unittest.TestCase):
    def setUp(self):
        self.graph = nx.DiGraph([("x", "y")])
        self.spec = {"n": 80, "dimensions": [2, 5, 10, 15, 20, 25]}
        self.task = dict(size=2, network="toy", rep=0, seed=10876811635031464325)

    def group(self):
        return paired.TableGroup(self.graph, self.spec, 3704481, 2, bn_decomp)

    def test_shared_inputs_and_scores(self):
        with patch.object(discrete, "sample", wraps=discrete.sample) as draw:
            group = self.group()
            result = group.run(self.task)
            with patch.object(paired, "_WIDTH", 1):
                split = group.run(self.task)
            draw.assert_called_once()
        self.assertEqual(result["model_seed"], 8907439263482875511)
        rng = np.random.default_rng(self.task["seed"])
        query = tuple(rng.choice(list(self.graph), 2, replace=False))
        self.assertEqual(result["query"], " ".join(query))

        # Independently enumerate the four probabilities on the same input.
        rng = np.random.default_rng(result["model_seed"])
        truth = discrete.random_model(self.graph, rng)
        fitted = discrete.global_mle(self.graph, discrete.sample(truth, 80, rng))

        def joint(m):
            return m["x"][1][:, None] * m["y"][1]

        mse = np.mean((joint(truth) - joint(fitted))**2)
        self.assertEqual(len(group.setup), 24)
        self.assertEqual(len({id(e) for e in group.engines.values()}), 6)
        for arm in paired._ARMS:
            stages = [group.setup[f"{arm}_{phase}_s"] for phase in ("tree", "fit", "init")]
            self.assertTrue(all(t >= 0 for t in stages))
            self.assertAlmostEqual(sum(stages), group.setup[arm + "_setup_s"])
            for row in (result, split):
                self.assertGreaterEqual(row[arm + "_s"], 0)
                self.assertAlmostEqual(row[arm + "_mse"], mse)
                self.assertAlmostEqual(row[arm + "_rmse"], mse**.5)
                self.assertLessEqual(row["max_abs_diff"], 1e-11)
        json.dumps(dict(**group.setup, **result), allow_nan=False)

    def test_balanced_order(self):
        orders = [paired._order(i) for i in range(6)]
        for position in zip(*orders):
            self.assertEqual(set(position), set(paired._ARMS))
        self.assertEqual(len({p for order in orders for p in zip(order, order[1:])}), 30)

    def test_timer_includes_creation_and_exhaustion(self):
        group = self.group()
        original = group.engines["new_decom"]
        clock = [0.]

        class MeasuredStream:
            def joint_blocks(self, query, width):
                clock[0] += 1
                def generate():
                    clock[0] += 2
                    yield from original.joint_blocks(query, width=width)
                    clock[0] += 4
                return generate()

        group.engines["new_decom"] = MeasuredStream()
        with patch.object(paired, "perf_counter", side_effect=lambda: clock[0]):
            row = group.run(self.task)
        self.assertEqual(row["new_decom_s"], 7)
        self.assertEqual(row["old_decom_s"], 0)

    def test_bad_blocks_and_zero_support(self):
        self.spec["n"] = 1  # Fitted joint has a single nonzero cell.
        group = self.group()
        with self.assertRaises(ValueError):
            group.run(dict(self.task, size=5))
        arm = group.engines["new_bp"]
        good = arm.query(("x", "y"))
        tiny = good + 1e-18
        for blocks, reason in [
            ([], "missing"), ([good, good], "extra"), ([good.ravel()], "invalid"),
            ([np.full((2, 2), np.nan)], "invalid"), ([tiny], "supports")
        ]:
            with self.subTest(reason=reason), patch.object(arm, "joint_blocks", return_value=blocks):
                with self.assertRaisesRegex(ArithmeticError, reason):
                    group.run(self.task)
