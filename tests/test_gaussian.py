import math
import unittest

import networkx as nx
import numpy as np
from numpy.testing import assert_allclose
from scipy.linalg import sqrtm

from bn_decomp import gaussian
from bn_decomp.tree import build_tree


class GaussianLearningTests(unittest.TestCase):
    def test_variance_convention_and_ancestral_sampling(self):
        graph = nx.DiGraph([("a", "b")])
        rng = np.random.default_rng(37)
        model = gaussian.random_model(graph, rng)
        reference = np.random.default_rng(37)
        self.assertEqual(model["a"][1][0], reference.normal(0, 0.1))
        self.assertEqual(model["a"][2], abs(reference.normal(0, 0.1)))

        # A = 2 + e_a, B = 1 - 3 A + e_b, variances 4 and 0.25.
        model = {"a": ((), [2], 4), "b": (("a",), [1, -3], 0.25)}
        mean, cov = gaussian.joint(model, ["b", "a"])
        assert_allclose(mean, [-5, 2])
        assert_allclose(cov, [[36.25, -12], [-12, 4]])
        data = gaussian.sample(model, 100_000, rng)
        self.assertAlmostEqual(np.var(data["a"]), 4, delta=0.08)
        self.assertAlmostEqual(np.var(data["b"] + 3 * data["a"]), 0.25, delta=0.005)

    def test_n_denominator_at_root_and_nonroot(self):
        graph = nx.DiGraph([("x", "y")])
        data = {"y": [2, 0, 4, 2], "x": [-1, -1, 1, 1]}
        model = gaussian.local_mle(graph, build_tree(graph), data)
        assert_allclose(model["x"][1], [0])
        assert_allclose(model["y"][1], [2, 1])
        self.assertAlmostEqual(model["x"][2], 1)
        self.assertAlmostEqual(model["y"][2], 1)

    def test_complete_families_across_components(self):
        g = nx.DiGraph([("a", "c"), ("b", "c"), ("c", "d"), ("e", "f")])
        g.add_node("isolated")
        tree = build_tree(g)
        rng = np.random.default_rng(101)
        data = gaussian.sample(gaussian.random_model(g, rng), 256, rng)
        full = gaussian.global_mle(g, data)
        local = gaussian.local_mle(g, tree, data)
        self.assertEqual(set(local), set(g))
        for v in full:
            self.assertEqual(full[v][0], local[v][0])
            assert_allclose(full[v][1], local[v][1])
            self.assertAlmostEqual(full[v][2], local[v][2])

        broken = nx.Graph([(frozenset("ac"), frozenset("bc"))])
        with self.assertRaises(ValueError):
            gaussian.local_mle(g.subgraph("abc"), broken, data)

    def test_invalid_data(self):
        graph = nx.DiGraph([("x", "y")])
        for x in ([1, 1, 1], [1, np.nan, 3], [1, 2]):
            with self.subTest(x=x), self.assertRaises(ValueError):
                gaussian.global_mle(graph, {"x": x, "y": [1, 4, 2]})

    def test_trial_uses_estimate_as_first_argument(self):
        g = nx.DiGraph([("x", "y")])
        tree = build_tree(g)
        rng = np.random.default_rng(76)
        truth = gaussian.random_model(g, rng)
        fit = gaussian.global_mle(g, gaussian.sample(truth, 500, rng))
        expected = gaussian.distances(*gaussian.joint(fit), *gaussian.joint(truth))
        actual = gaussian.trial(g, tree, 500, np.random.default_rng(76))
        self.assertNotAlmostEqual(expected["kl"], expected["reverse_kl"])
        for key in expected:
            self.assertAlmostEqual(actual[key], expected[key])


class GaussianDistanceTests(unittest.TestCase):
    def test_scalar_direction_and_square_roots(self):
        d = gaussian.distances([1], [[4]], [0], [[1]])
        self.assertAlmostEqual(d["kl"], (4 - math.log(4)) / 2)
        self.assertAlmostEqual(d["reverse_kl"], (math.log(4) - 0.5) / 2)
        self.assertAlmostEqual(d["hellinger2"], 1 - math.sqrt(0.8) * math.exp(-0.05))
        self.assertAlmostEqual(d["hellinger"] ** 2, d["hellinger2"])
        self.assertAlmostEqual(d["wasserstein2"], 2)
        self.assertAlmostEqual(d["wasserstein"], math.sqrt(2))

    def test_noncommuting_covariances(self):
        p, q = np.array([[3, -1], [-1, 2]]), np.array([[1, 0.3], [0.3, 2]])
        diff = np.array([0.25, 2])
        d = gaussian.distances(diff, p, [0, 0], q)
        kl = (np.trace(np.linalg.solve(q, p)) + diff @ np.linalg.solve(q, diff)
              - 2 + np.log(np.linalg.det(q) / np.linalg.det(p))) / 2
        avg = (p + q) / 2
        bc = ((np.linalg.det(p) * np.linalg.det(q)) ** 0.25 / np.sqrt(np.linalg.det(avg))
              * np.exp(-diff @ np.linalg.solve(avg, diff) / 8))
        w2 = diff @ diff + np.trace(p + q - 2 * sqrtm(sqrtm(p) @ q @ sqrtm(p)))
        self.assertAlmostEqual(d["kl"], kl)
        self.assertAlmostEqual(d["hellinger2"], 1 - bc)
        self.assertAlmostEqual(d["wasserstein2"], w2)

    def test_underflowing_determinant_and_invalid_covariance(self):
        tiny = 1e-100 * np.eye(6)
        d = gaussian.distances(np.zeros(6), tiny, np.zeros(6), tiny)
        for name, value in d.items():
            self.assertAlmostEqual(value, 1 if name == "condition" else 0)
        with self.assertRaises(np.linalg.LinAlgError):
            gaussian.distances([0], [[0]], [0], [[1]])
