"""Exact tree inference for a fixed fit, including evidence on shared separators."""
import networkx as nx
import numpy as np

from .calibrated import CalibratedPlan
from .discrete import validate
from .factor import Factor, blocks, eliminate, evaluate
from .tree import prune


def traversal(tree):
    root = max(tree, key=tree.degree)
    return root, list(nx.bfs_edges(tree, root))


def assign(tree, model):
    validate(model)
    if not nx.is_tree(tree) or set().union(*tree) != set(model):
        raise ValueError("model and tree disagree")
    potentials = {c: [] for c in tree}
    owners = {}
    for v, (pa, p) in model.items():
        family = pa + (v,)
        bags = [c for c in tree if v in c]
        if not nx.is_connected(tree.subgraph(bags)):
            raise ValueError(f"disconnected clusters for {v}")
        owner = next((c for c in bags if c.issuperset(family)), None)
        if owner is None:
            raise ValueError(f"missing family of {v}")
        owners[v] = owner
        potentials[owner].append(Factor(family, p))
    return potentials, owners


def calibrate(tree, potentials):
    """Both directions of each edge, by one collect and one distribute pass."""
    _, edges = traversal(tree)
    messages = {}

    def send(a, b):
        incoming = [messages[c, a] for c in tree[a] if c != b]
        messages[a, b] = evaluate(potentials[a] + incoming, tuple(sorted(a & b)))

    for a, b in reversed(edges):
        send(b, a)
    for a, b in edges:
        send(a, b)
    return messages


class Decomposition:
    """A calibrated model. Pruning integrates discarded leaves without refitting."""

    def __init__(self, tree, model):
        self.tree = tree
        self.nodes = set(model)
        self.potentials, self.owners = assign(tree, model)
        self.messages = calibrate(tree, self.potentials)
        # Subclasses such as BP and Lossless have their own representations.
        self._plan = None
        if type(self) is Decomposition:
            _, edges = traversal(tree)
            self._plan = CalibratedPlan.compile(tree, edges, self.potentials, self.messages)

    def _active(self, query, evidence):
        return prune(self.tree, query, evidence)

    def _inputs(self, c, active):
        return self.potentials[c] + [
            self.messages[n, c] for n in self.tree[c] if n not in active
        ]

    def _collect(self, query, evidence):
        if (not query or len(set(query)) != len(query) or set(query) & evidence.keys()
                or not (set(query) | evidence.keys()) <= self.nodes
                or any(x not in (0, 1) for x in evidence.values())):
            raise ValueError("need distinct known query and evidence nodes and binary observations")
        if self._plan is not None:
            return self._plan.collect(query, evidence)
        active = self._active(query, evidence)
        root, edges = traversal(active)
        buckets = {c: [f.restrict(evidence) for f in self._inputs(c, active)] for c in active}
        # Keep requested axes when passing sum-product messages up the tree.
        # Messages remain factorized until their variables need to be summed.
        for parent, child in reversed(edges):
            keep = (child & parent) | set(query)
            buckets[parent].extend(eliminate(buckets.pop(child), keep, limit=16))
        return eliminate(buckets[root], query, limit=16)

    def joint_blocks(self, query, width=19):
        """Stream the unconditional joint marginal in C order."""
        query = tuple(query)
        yield from blocks(self._collect(query, {}), query, width)

    def query(self, query, evidence=None):
        """Array axes follow query exactly. Impossible observations raise."""
        query = tuple(query)
        observations = {v: int(x) if x in (0, 1) else x for v, x in (evidence or {}).items()}
        factors = self._collect(query, observations)
        joint = evaluate(factors, query).values
        total = joint.sum()
        if not np.isfinite(total) or total <= 0:
            raise ValueError("evidence has zero or non-finite probability")
        return joint / total
