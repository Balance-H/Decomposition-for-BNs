"""Check all induced scopes against independent direct counts on each fit."""
import unittest

import networkx as nx
import numpy as np

from bn_decomp.discrete import fit_family, local_plan
from bn_decomp.parallel import ParallelMLE, serial_plan, _counter
from bn_decomp.tree import build_tree


class ScheduleTests(unittest.TestCase):
    def test_counts_reuse_and_projection(self):
        rng = np.random.default_rng(122)
        parents = list("abcdefgh")
        g = nx.DiGraph([(v, "x") for v in parents] + [("x", "y"), ("x", "z")])
        plan = local_plan(g, build_tree(g), cancel=False)
        for native in (False, True) if _counter() else (False,):
            with ParallelMLE(plan, 9, native=native) as engine:
                pool = engine.pool
                for n in (7, 1033, 1):
                    data = {v: rng.integers(2, size=n, dtype=np.uint8) for v in g}
                    expected = {v: a.copy() for v, a in data.items()}
                    result = engine.fit(data)
                    self.assertIs(pool, engine.pool)
                    direct = serial_plan(plan[0], native=native).fit(data)
                    for v in g:
                        np.testing.assert_array_equal(result[v][1], direct[v][1])
                        np.testing.assert_array_equal(data[v], expected[v])
                        self.assertTrue(data[v].flags.writeable)
                    for group in plan[1]:
                        for v, pa in group.items():
                            np.testing.assert_array_equal(engine.local_tables[v, pa],
                                                          fit_family(data, v, pa)[1])
                self.assertIn(("x", ()), engine.projections)

    def test_unsupported_values(self):
        model = serial_plan({"a": ()})
        for bad in ([0, 2], [-1], [np.nan], []):
            with self.assertRaises(ValueError):
                model.fit({"a": bad})
        with self.assertRaises(ValueError):
            ParallelMLE(({"a": ()}, [], 1), 1)
