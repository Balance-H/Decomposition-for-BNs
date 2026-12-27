"""Independent small-state checks for the Figure 3 Monte Carlo estimates."""

import itertools
import math
import unittest

import numpy as np

from bn_decomp.metrics import discrete_metrics


def enumerate_joint(model):
    nodes = sorted(model)
    result = []
    for values in itertools.product((0, 1), repeat=len(nodes)):
        x = dict(zip(nodes, values))
        result.append(math.prod(
            table[tuple(x[v] for v in parents) + (x[node],)]
            for node, (parents, table) in model.items()
        ))
    return np.array(result)


class DiscreteMetricsTests(unittest.TestCase):
    def test_exact_reference_and_parent_order(self):
        # Two roots and a collider. Q reverses both parent axes and root order.
        p = {"a": ((), np.array([.92, .08])), "b": ((), np.array([.2, .8])),
             "c": (("a", "b"), np.array([[[.15, .85], [.94, .06]], [[.25, .75], [.5, .5]]]))}
        q = {"b": ((), np.array([.5, .5])), "a": ((), np.array([.35, .65])),
             "c": (("b", "a"), np.array([[[1., 0.], [.02, .98]], [[.1, .9], [.5, .5]]]))}
        u, v = enumerate_joint(p), enumerate_joint(q)
        support = v > 0
        kl = np.sum(v[support] * np.log(v[support] / u[support]))
        h2 = .5 * np.sum((np.sqrt(u) - np.sqrt(v)) ** 2)
        bd = -np.log(np.sqrt(u * v).sum())
        r = discrete_metrics(p, q, np.random.default_rng(26), draws=60000, sweeps=2)
        self.assertAlmostEqual(kl, r["kl"], delta=5 * r["kl_se"])
        self.assertAlmostEqual(h2, r["hellinger2"], delta=.01)
        self.assertAlmostEqual(math.sqrt(h2), r["hellinger"], delta=.01)
        self.assertAlmostEqual(bd, r["bhattacharyya"], delta=.02)

    def test_deterministic_modes_and_seed(self):
        model = {"a": ((), np.array([.3, .7])), "b": (("a",), np.eye(2))}
        same = discrete_metrics(model, model, np.random.default_rng(7))
        self.assertTrue(all(value == 0 for value in same.values()))
        other = {**model, "a": ((), np.array([.54, .46]))}
        r = discrete_metrics(model, other, np.random.default_rng(7))
        self.assertEqual(r, discrete_metrics(model, other, np.random.default_rng(7)))
        self.assertAlmostEqual(r["kl"], .54 * math.log(.54 / .3) + .46 * math.log(.46 / .7),
                               delta=5 * r["kl_se"])

    def test_sampling_noise_is_retained(self):
        p = {"x": ((), np.array([.499, .501]))}
        q = {"x": ((), np.array([.5, .5]))}
        values = [discrete_metrics(p, q, np.random.default_rng(i), draws=2)["kl"]
                  for i in range(20)]
        self.assertLess(min(values), 0)
        self.assertGreater(max(values), 0)

    def test_tiny_overlap(self):
        p = {"x": ((), np.array([1., 1e-100]))}
        q = {"x": ((), np.array([1e-100, 1.]))}
        r = discrete_metrics(p, q, np.random.default_rng(9))
        self.assertAlmostEqual(r["bhattacharyya"], -math.log(2e-50))
        self.assertAlmostEqual(r["kl"], -math.log(1e-100))

    def test_disjoint_support(self):
        p = {"x": ((), np.array([1., 0.]))}
        q = {"x": ((), np.array([0., 1.]))}
        r = discrete_metrics(p, q, np.random.default_rng(1))
        self.assertEqual(r["kl"], math.inf)
        self.assertEqual(r["bhattacharyya"], math.inf)
        self.assertEqual(r["hellinger"], 1.)

    def test_invalid_models_and_sampling_plan(self):
        p = {"x": ((), np.array([.3, .7]))}
        rng = np.random.default_rng(7)
        for q in ({}, {"x": ((), np.array([1.]))}, {"x": (("y",), np.eye(2))}):
            with self.assertRaises(ValueError):
                discrete_metrics(p, q, rng)
        for options in ({"draws": 1}, {"sweeps": 0}):
            with self.assertRaises(ValueError):
                discrete_metrics(p, p, rng, **options)
