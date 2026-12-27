"""Structural checks for the paper algorithms, independent of the BN data files."""

import unittest
from itertools import combinations

import networkx as nx

from bn_decomp.tree import build_tree, is_d_convex, prune


def dag(*arcs):
    g = nx.DiGraph()
    g.add_edges_from(arcs)
    return g


class TreeTests(unittest.TestCase):
    def check_decomposition(self, g, tree, convex=True):
        self.assertTrue(nx.is_tree(tree))
        self.assertEqual(set(g), set().union(*tree))
        self.assertTrue(all(isinstance(c, frozenset) and c for c in tree))
        for a, b in combinations(tree, 2):
            self.assertFalse(a <= b or b <= a)
        for v in g:
            covering = [c for c in tree if v in c]
            self.assertTrue(nx.is_connected(tree.subgraph(covering)))
            self.assertTrue(any(set(g.pred[v]) <= c for c in covering))
        moral = nx.moral_graph(g)
        for a, b, attrs in tree.edges(data=True):
            sep = a & b
            self.assertEqual(attrs["separator"], sep)
            self.assertEqual(attrs["weight"], len(sep))
            if convex:
                self.assertTrue(is_d_convex(g, sep))
            # Deleting the separator must disconnect the two exclusive sides.
            cut = tree.copy()
            cut.remove_edge(a, b)
            left = set().union(*nx.node_connected_component(cut, a)) - sep
            right = set().union(*nx.node_connected_component(cut, b)) - sep
            self.assertTrue(left and right and left.isdisjoint(right))
            self.assertFalse(any(set(moral[v]) & right for v in left))

    def test_singleton_and_complete_dag(self):
        for labels in ("x", "abcd"):
            g = nx.DiGraph()
            g.add_nodes_from(labels)
            g.add_edges_from(combinations(labels, 2))
            for convex in (True, False):
                tree = build_tree(g, convex=convex)
                self.assertEqual(list(tree), [frozenset(labels)])
                self.check_decomposition(g, tree, convex)
                self.assertEqual(list(prune(tree, labels[:1])), list(tree))

    def test_d_convexity_and_contraction(self):
        # The paths through a common parent and a common child behave differently.
        self.assertTrue(is_d_convex(dag("bd", "cd"), "bc"))
        self.assertFalse(is_d_convex(dag("ab", "ac"), "bc"))
        g = dag("ab", "ac", "bd", "cd", "de")
        self.assertTrue(is_d_convex(g, "abc"))
        self.assertTrue(is_d_convex(g, ""))
        unmerged = build_tree(g, convex=False)
        self.assertEqual(set(unmerged), set(map(frozenset, ["abc", "bcd", "de"])))
        merged = build_tree(g)
        self.assertEqual(set(merged), set(map(frozenset, ["abcd", "de"])))
        self.check_decomposition(g, unmerged, False)
        self.check_decomposition(g, merged)

    def test_component_product(self):
        g = dag("ab", "cd")
        g.add_node("z")
        tree = build_tree(g)
        self.assertEqual(set(tree), set(map(frozenset, ["ab", "cd", "z"])))
        self.assertTrue(all(not (a & b) for a, b in tree.edges))
        self.check_decomposition(g, tree)
        self.assertEqual(list(prune(tree, ["z"])), [frozenset({"z"})])

    def test_pruning_preserves_query_evidence_and_cluster_identity(self):
        tree = build_tree(dag("ab", "bc", "cd", "de", "ef"))
        result = prune(tree, ["b"], evidence=["e"])
        self.assertEqual(set(result), set(map(frozenset, ["bc", "cd", "de"])))
        self.assertTrue(all(any(c is original for original in tree) for c in result))
        self.assertEqual(len(tree), 5)
        # A query shared by the last two leaves must retain one cluster.
        single = prune(tree, ["c"])
        self.assertEqual(len(single), 1)
        self.assertIn("c", next(iter(single)))

    def test_invalid_input(self):
        for bad in (nx.DiGraph(), nx.Graph(), dag("ab", "ba"), nx.MultiDiGraph(dag("ab"))):
            with self.assertRaises(ValueError):
                build_tree(bad)
        with self.assertRaises(ValueError):
            is_d_convex(dag("ab"), ["z"])
        for query in ([], ["z"]):
            with self.assertRaises(ValueError):
                prune(build_tree(dag("ab")), query)

    def test_all_ordered_dags_on_four_vertices(self):
        arcs = list(combinations("abcd", 2))
        for mask in range(1 << len(arcs)):
            g = nx.DiGraph()
            g.add_nodes_from("abcd")
            g.add_edges_from(edge for i, edge in enumerate(arcs) if mask & (1 << i))
            with self.subTest(edges=list(g.edges)):
                self.check_decomposition(g, build_tree(g))
                self.check_decomposition(g, build_tree(g, convex=False), False)

    def test_minimal_triangulation(self):
        # Co-parents induce a chordless four-cycle on a,b,c,d.
        g = dag("ae", "be", "bf", "cf", "cg", "dg", "dh", "ah")
        original = nx.moral_graph(g)
        self.assertFalse(nx.is_chordal(original))
        tree = build_tree(g, convex=False)
        self.check_decomposition(g, tree, False)
        triangulated = original.copy()
        for clique in tree:
            triangulated.add_edges_from(combinations(clique, 2))
        self.assertTrue(nx.is_chordal(triangulated))
        self.assertEqual(triangulated.size() - original.size(), 1)
        self.assertEqual(set(tree), set(map(frozenset, nx.find_cliques(triangulated))))
