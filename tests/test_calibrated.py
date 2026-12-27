"""Check compiled subtree selection independently of the elimination order."""
from itertools import combinations
import unittest
from unittest.mock import patch

import networkx as nx
import numpy as np
from numpy.testing import assert_allclose

from bn_decomp.baselines import BeliefPropagation, Lossless
from bn_decomp.calibrated import CalibratedPlan
from bn_decomp.discrete import random_model
from bn_decomp.inference import Decomposition
from bn_decomp.tree import build_tree
from tests.test_inference import enumerate_query


class CalibratedTests(unittest.TestCase):
    def test_subtrees_without_global_root_and_shared_variables(self):
        # The highest-degree bag is ab. Queries below it must use a local
        # root marginal, not a conditional given a discarded separator.
        tree = nx.Graph()
        for a, b in (("ab", "bc"), ("ab", "bf"), ("ab", "bg"),
                     ("bc", "cd"), ("cd", "de")):
            tree.add_edge(frozenset(a), frozenset(b))
        graph = nx.DiGraph([tuple(edge) for edge in ("ab", "bc", "cd", "de", "bf", "bg")])
        model = random_model(graph, np.random.default_rng(451))
        engine = Decomposition(tree, model)
        self.assertIsNotNone(engine._plan)
        with patch("bn_decomp.inference.prune", side_effect=AssertionError):
            for a, b in combinations("abcdefg", 2):
                q = (b, a)
                observed = next(v for v in "cgd" if v not in q)
                for obs in ({}, {observed: 1}):
                    assert_allclose(engine.query(q, obs), enumerate_query(model, q, obs),
                                    atol=1e-13, rtol=1e-13)

    def test_zero_separator_and_incompatible_evidence(self):
        graph = nx.DiGraph([("a", "b"), ("a", "c"), ("b", "d"), ("c", "e")])
        model = random_model(graph, np.random.default_rng(207))
        model["a"] = (), np.array([1.0, 0.0])
        model["b"] = ("a",), np.eye(2)
        engine = Decomposition(build_tree(graph), model)
        with self.assertRaisesRegex(ValueError, "zero"):
            engine.query("ed", {"a": 1})
        with self.assertRaisesRegex(ValueError, "zero"):
            engine.query("e", {"a": 0, "d": 1, "b": 1})
        for obs in ({}, {"a": 0}, {"b": 0, "c": 1}):
            assert_allclose(engine.query("ed", obs), enumerate_query(model, "ed", obs))

    def test_interface_projection_keeps_private_evidence(self):
        # A private parent participates in the marginal whenever observed.
        g = nx.DiGraph([("u", "h"), ("h", "x"), ("h", "y")])
        g.add_nodes_from("abcdefgij")
        center = frozenset("uhabcdefgij")
        tree = nx.Graph([(center, frozenset("hx")), (center, frozenset("hy"))])
        model = random_model(g, np.random.default_rng(812))
        engine = Decomposition(tree, model)
        self.assertTrue(engine._plan.interfaces)
        for q, obs in (("xy", {}), ("yx", {"u": 0}), ("xuy", {"h": 1})):
            assert_allclose(engine.query(q, obs), enumerate_query(model, q, obs),
                            atol=1e-13, rtol=1e-13)

    def test_wide_bag_stays_factored(self):
        graph = nx.DiGraph()
        graph.add_nodes_from(f"x{i}" for i in range(24))
        tree = nx.Graph()
        tree.add_node(frozenset(graph))
        model = random_model(graph, np.random.default_rng(10))
        with patch("bn_decomp.calibrated.multiply", side_effect=AssertionError):
            engine = Decomposition(tree, model)
            self.assertIsNone(engine._plan)
            assert_allclose(engine.query(["x0"], {"x1": 1}), model["x0"][1])

    def test_baselines_do_not_compile_or_share_model_state(self):
        graph = nx.DiGraph([("x", "y"), ("y", "z")])
        tree = build_tree(graph, convex=False)
        rng = np.random.default_rng(126)
        a, b = random_model(graph, rng), random_model(graph, rng)
        first, second = Decomposition(tree, a), Decomposition(tree, b)
        with patch.object(CalibratedPlan, "compile", side_effect=AssertionError):
            for method in (Lossless, BeliefPropagation):
                engine = method(tree, a)
                assert_allclose(engine.query("zx"), enumerate_query(a, "zx", {}))
        assert_allclose(first.query("xz"), enumerate_query(a, "xz", {}))
        assert_allclose(second.query("xz"), enumerate_query(b, "xz", {}))
