"""Cross-check exact inference against enumeration, independent of axis order."""
from itertools import combinations, product
from math import prod
import unittest

import networkx as nx
import numpy as np

from bn_decomp.baselines import BeliefPropagation, Lossless
from bn_decomp.discrete import (global_mle, local_mle, local_plan, random_model,
                                sample, validate)
from bn_decomp.factor import Factor
from bn_decomp.inference import Decomposition
from bn_decomp.parallel import ParallelMLE
from bn_decomp.tree import build_tree


def enumerate_query(model, query, evidence):
    out = np.zeros((2,) * len(query))
    for assignment in product((0, 1), repeat=len(model)):
        x = dict(zip(model, assignment))
        if all(x[v] == value for v, value in evidence.items()):
            out[tuple(x[v] for v in query)] += prod(
                table[tuple(x[v] for v in pa + (child,))]
                for child, (pa, table) in model.items())
    return out / out.sum()


def engines(g, model):
    jt = build_tree(g, convex=False)
    return Decomposition(build_tree(g), model), Lossless(jt, model), BeliefPropagation(jt, model)


class ExactTests(unittest.TestCase):
    def test_enumeration_and_mle_on_all_ordered_four_node_dags(self):
        rng = np.random.default_rng(32)
        arcs = list(combinations("abcd", 2))
        for mask in range(64):
            g = nx.DiGraph()
            g.add_nodes_from("abcd")
            g.add_edges_from(edge for i, edge in enumerate(arcs) if mask & (1 << i))
            model = random_model(g, rng)
            data = sample(model, 17, rng)
            local = local_mle(g, build_tree(g), data)
            direct = global_mle(g, data)
            for node, (pa, table) in direct.items():
                self.assertEqual(pa, local[node][0])
                np.testing.assert_array_equal(local[node][1], table)
            for fit in (model, local):
                reference = enumerate_query(fit, "da", {})
                for engine in engines(g, fit):
                    np.testing.assert_allclose(engine.query("da"), reference, atol=1e-13)
                    streamed = np.stack(list(engine.joint_blocks("da", width=1)))
                    np.testing.assert_allclose(streamed, reference, atol=1e-13)
                    if fit is model:
                        np.testing.assert_allclose(engine.query("da", {"c": 1}),
                                                   enumerate_query(model, "da", {"c": 1}), atol=1e-13)

    def test_zero_separator_missing_rows_and_states(self):
        g = nx.DiGraph([("a", "b"), ("b", "c"), ("b", "d")])
        data = {"a": [0, 1, 1], "b": [0, 0, 0], "c": [1, 0, 0], "d": [1, 1, 0]}
        fit = global_mle(g, data)
        np.testing.assert_array_equal(fit["c"][1][1], [.5, .5])
        for engine in engines(g, fit):
            with self.assertRaises(ValueError):
                engine.query("d", {"b": 1})
            np.testing.assert_allclose(engine.query("dba"), enumerate_query(fit, "dba", {}))
        with self.assertRaises(ValueError):
            global_mle(g, dict(data, c=[0, 1, 2]))

    def test_permuted_families_and_nonconvex_separator(self):
        g = nx.DiGraph([("a", "b"), ("a", "c"), ("b", "d"), ("c", "d"), ("d", "e")])
        model = random_model(g, np.random.default_rng(45))
        pa, table = model["d"]
        model["d"] = (pa[::-1], table.swapaxes(0, 1))
        for engine in engines(g, model):
            for q in ("be", "eb", "a", "ecb"):
                np.testing.assert_allclose(engine.query(q, {"d": 0}),
                                           enumerate_query(model, q, {"d": 0}), atol=1e-13)

    def test_collapse_is_not_refitting(self):
        g = nx.DiGraph([("a", "c"), ("b", "c"), ("c", "d")])
        data = dict(a=[0, 0, 1, 1], b=[0, 0, 1, 1], c=[0, 0, 0, 0], d=[0, 0, 1, 1])
        fit = global_mle(g, data)
        result = Decomposition(build_tree(g), fit).query("dc")
        np.testing.assert_allclose(result, enumerate_query(fit, "dc", {}))
        refit = global_mle(g.subgraph("cd"), data)
        self.assertAlmostEqual(result[:, 1].sum(), .25)
        self.assertEqual(refit["c"][1][1], 0.)

    def test_singleton(self):
        g = nx.DiGraph()
        g.add_node("x")
        fit = global_mle(g, dict(x=[0, 0]))
        for engine in engines(g, fit):
            np.testing.assert_array_equal(engine.query("x"), [1, 0])
            for bad in ([], ["z"], ["x", "x"]):
                with self.assertRaises(ValueError):
                    engine.query(bad)

    def test_full_local_parallel_plan(self):
        g = nx.DiGraph([("a", "b"), ("b", "c"), ("b", "d"), ("d", "e")])
        rng = np.random.default_rng(618)
        data = sample(random_model(g, rng), 150, rng)
        plan = local_plan(g, build_tree(g), cancel=False)
        with ParallelMLE(plan, 2) as workers:
            fit = workers.fit(data)
        for node, (pa, table) in global_mle(g, data).items():
            self.assertEqual(fit[node][0], pa)
            np.testing.assert_array_equal(fit[node][1], table)

    def test_integer_support_division(self):
        f = Factor(("x",), np.array([0, 1]))
        np.testing.assert_array_equal(f.divide(f).values, [0., 1.])

    def test_invalid_tables(self):
        for p in (np.array([.5]), np.array([.6, .5]), np.array([-1., 2.]), np.array([np.nan, 1])):
            with self.assertRaises(ValueError):
                validate({"x": ((), p)})
        with self.assertRaises(ValueError):
            Factor(("x", "x"), np.ones((2, 2)))
        with self.assertRaises(ValueError):
            Factor(("x",), np.ones(2)).divide(Factor(("x",), np.array([0., 1.])))
