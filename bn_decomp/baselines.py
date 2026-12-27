"""Junction-tree belief propagation and Wu's separator allocation (FLAIRS 2007)."""
from collections import deque

import networkx as nx

from .factor import multiply
from .inference import Decomposition, traversal


class BeliefPropagation(Decomposition):
    """Conventional calibrated junction tree, using the cliques touching Q or E."""

    def __init__(self, tree, model):
        super().__init__(tree, model)
        self.beliefs = {}
        for c in tree:
            incoming = [self.messages[n, c] for n in tree[c]]
            self.beliefs[c] = multiply(self.potentials[c] + incoming, sorted(c))

        self.conditionals = {}
        for c in tree:
            for n in tree[c]:
                sep = self.beliefs[c].marginal(c & n)
                self.conditionals[c, n] = self.beliefs[c].divide(sep)

    def _active(self, query, evidence):
        required = set(query) | set(evidence)
        tree = self.tree.copy()
        leaves = deque(c for c in tree if tree.degree(c) == 1)
        while leaves:
            c = leaves.popleft()
            if not c.isdisjoint(required):
                continue
            other = next(iter(tree[c]))
            tree.remove_node(c)
            if tree.degree(other) == 1:
                leaves.append(other)
        _, edges = traversal(tree)
        tree.graph["parent"] = {b: a for a, b in edges}
        return tree

    def _inputs(self, c, active):
        # Calibrated marginals already include the excluded branches.
        if c not in active.graph["parent"]:
            return [self.beliefs[c]]
        parent = active.graph["parent"][c]
        return [self.conditionals[c, parent]]


class Lossless(Decomposition):
    """Assign each separator's chain-rule conditionals away from CPT origins."""

    def __init__(self, tree, model):
        super().__init__(tree, model)
        allocated = {c: factors.copy() for c, factors in self.potentials.items()}
        order = {v: i for i, v in enumerate(model)}
        self.separators = {}
        for a, b in tree.edges:
            axes = tuple(sorted(a & b, key=order.get))
            sep = multiply([self.messages[a, b], self.messages[b, a]], axes)
            self.separators[a, b] = self.separators[b, a] = sep
            for i, v in enumerate(axes):
                numerator = sep.marginal(axes[:i+1])
                conditional = numerator.divide(sep.marginal(axes[:i]))
                path = nx.shortest_path(tree, a, self.owners[v])
                dest = a if b in path else b
                allocated[dest].append(conditional)

        _, edges = traversal(tree)
        self.potentials = {c: [multiply(parts, sorted(c))] for c, parts in allocated.items()}
        for a, b in edges:
            self.potentials[b] = [self.potentials[b][0].divide(self.separators[a, b])]

    def _active(self, query, evidence):
        return self.tree
