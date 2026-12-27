"""Minimal d-decomposition trees and local pruning (Algorithms 1, 2 and 4)."""

from collections import deque
from heapq import heapify, heappop, heappush
from itertools import combinations

import networkx as nx


def _check_dag(g):
    if not g or not nx.is_directed_acyclic_graph(g) or g.is_multigraph():
        raise ValueError("expected a nonempty simple DAG")


def _dc_test(g, moral, nodes):
    # The Markov boundary of V - nodes lies inside nodes.
    boundary = [x for x in nodes if any(y not in nodes for y in moral[x])]
    for u, v in combinations(boundary, 2):
        if g.has_edge(u, v) or g.has_edge(v, u):
            continue
        ancestors = nx.ancestors(g, u) | nx.ancestors(g, v) | {u, v}
        # Moralize *after* restricting to ancestors. A collider outside
        # this set must not introduce a spurious path between its parents.
        h = nx.moral_graph(g.subgraph(ancestors))
        h.remove_nodes_from(nodes - {u, v})
        if nx.has_path(h, u, v):
            return False
    return True


def is_d_convex(g: nx.DiGraph, nodes) -> bool:
    """Test d-convexity of an induced subgraph by the ancestral path criterion."""
    _check_dag(g)
    nodes = frozenset(nodes)
    if not nodes.issubset(g):
        raise ValueError("unknown vertex in the induced subgraph")
    return _dc_test(g, nx.moral_graph(g), nodes)


def _cliques(moral):
    """Maximal cliques of an MCS-M minimal triangulation (Berry et al.).

    Each unnumbered vertex keeps its already numbered neighbors, including
    fill edges. Reachability searches use only the original unnumbered graph.
    Ties follow the input vertex order.
    """
    adj = {v: set(moral[v]) for v in moral}
    numbered = {v: set() for v in moral}
    rank = {v: i for i, v in enumerate(moral)}
    bags = []
    while adj:
        pivot = max(adj, key=lambda v: len(numbered[v]))
        bags.append(frozenset(numbered[pivot] | {pivot}))
        neighbors = adj.pop(pivot)
        for v in neighbors:
            adj[v].remove(pivot)

        # A fill edge to v is needed iff some path has internal weights
        # strictly below v's weight. Expand the smallest path maximum first:
        # the first discovery of each endpoint minimizes that maximum.
        seen = neighbors.copy()
        promote = neighbors.copy()
        queue = [(len(numbered[v]), rank[v], v) for v in neighbors]
        heapify(queue)
        while queue:
            bound, _, u = heappop(queue)
            for v in adj[u] - seen:
                seen.add(v)
                weight = len(numbered[v])
                if bound < weight:
                    promote.add(v)
                heappush(queue, (max(bound, weight), rank[v], v))
        for v in promote:
            numbered[v].add(pivot)

    maximal = []
    for bag in sorted(bags, key=len, reverse=True):
        if not any(bag <= other for other in maximal):
            maximal.append(bag)
    return maximal


def _component_tree(g, moral, convex):
    cliques = _cliques(moral)
    overlap = nx.Graph()
    overlap.add_nodes_from(cliques)
    for a, b in combinations(cliques, 2):
        weight = len(a & b)
        if weight:
            overlap.add_edge(a, b, weight=weight)
    tree = nx.maximum_spanning_tree(overlap)
    if not convex:
        return tree

    # Algorithm 2. Contractions leave all surviving separators unchanged
    # by the running intersection property. Test each distinct separator once.
    merges = nx.utils.UnionFind(cliques)
    decisions = {}
    for a, b in tree.edges:
        s = a & b
        if s not in decisions:
            decisions[s] = _dc_test(g, moral, s)
        if not decisions[s]:
            merges.union(a, b)

    replacement = {}
    for group in merges.to_sets():
        cluster = frozenset().union(*group)
        replacement.update(dict.fromkeys(group, cluster))
    result = nx.Graph()
    result.add_nodes_from(replacement[c] for c in cliques)
    for a, b in tree.edges:
        if replacement[a] != replacement[b]:
            result.add_edge(replacement[a], replacement[b])
    return result


def build_tree(g: nx.DiGraph, *, convex=True) -> nx.Graph:
    """Build a d-decomposition tree, or its unmerged clique tree if requested.

    Nodes are frozensets. Independent components are joined by empty
    separators, whose factor is the scalar 1. A singleton yields one cluster.
    """
    _check_dag(g)
    moral = nx.moral_graph(g)
    result = nx.Graph()
    previous = None
    for component in nx.connected_components(moral):
        # Preserve the input order even when subgraph iteration is set-based.
        sub = nx.Graph()
        sub.add_nodes_from(v for v in g if v in component)
        sub.add_edges_from(moral.subgraph(component).edges)
        part = _component_tree(g, sub, convex)
        result.update(part)
        root = next(iter(part))
        if previous is not None:
            result.add_edge(previous, root)
        previous = root
    for a, b in result.edges:
        result.edges[a, b].update(separator=a & b, weight=len(a & b))
    return result


def prune(tree: nx.Graph, query, evidence=()) -> nx.Graph:
    """Return a copy with leaves unnecessary for the query or evidence removed."""
    required = frozenset(query) | frozenset(evidence)
    if not tree or tree.is_directed() or not nx.is_tree(tree):
        raise ValueError("expected an undirected cluster tree")
    if not required or not required.issubset(frozenset().union(*tree)):
        raise ValueError("expected query or evidence vertices in the tree")

    result = tree.copy()
    leaves = deque(c for c in result if result.degree(c) == 1)
    while leaves and len(result) > 1:
        leaf = leaves.popleft()
        neighbor = next(iter(result[leaf]))
        # By running intersection, variables unique to this leaf are exactly
        # those absent from its one remaining neighbor.
        if required.isdisjoint(leaf - neighbor):
            result.remove_node(leaf)
            if result.degree(neighbor) == 1:
                leaves.append(neighbor)
    return result
