"""Binary Bayesian networks. CPT axes are parents in order, then child."""
from collections import Counter

import networkx as nx
import numpy as np


def families(graph):
    return {v: tuple(sorted(graph.predecessors(v))) for v in nx.lexicographical_topological_sort(graph)}


def validate(model):
    if not model:
        raise ValueError("empty model")
    seen = set()
    for v, (pa, p) in model.items():
        if len(pa) != len(set(pa)) or not set(pa) <= seen:
            raise ValueError(f"missing, repeated or non-topological parents of {v}")
        if (p.shape != (2,) * (1 + len(pa)) or not np.isfinite(p).all()
                or np.any(p < 0) or not np.allclose(p.sum(axis=-1), 1, rtol=0, atol=1e-12)):
            raise ValueError(f"invalid binary CPT for {v}")
        seen.add(v)


def random_model(graph, rng):
    """Two independent uniform weights per parent configuration, normalized."""
    model = {}
    for v, pa in families(graph).items():
        raw = rng.random((2,) * (1 + len(pa)))
        model[v] = (pa, raw / raw.sum(axis=-1, keepdims=True))
    return model


def sample(model, n, rng):
    validate(model)
    if n < 1:
        raise ValueError("positive sample size required")
    data = {}
    for v, (pa, table) in model.items():
        index = tuple(data[p] for p in pa) + (1,)
        data[v] = (rng.random(n) < table[index]).astype(np.uint8)
    return data


def binary_data(data, nodes):
    out = {}
    n = None
    for v in nodes:
        a = np.asarray(data[v])
        if a.ndim != 1 or not a.size or (n is not None and len(a) != n):
            raise ValueError("need equally sized nonempty columns")
        if not ((a == 0) | (a == 1)).all():
            raise ValueError(f"non-binary column {v}")
        n = len(a)
        out[v] = np.ascontiguousarray(a, dtype=np.uint8)
    return out


def fit_family(data, v, pa):
    """MLE on validated columns. Unobserved rows are unidentified, use 1/2."""
    scope = pa + (v,)
    index = data[scope[0]].astype(np.min_scalar_type((1 << len(scope)) - 1), copy=True)
    for col in scope[1:]:
        index *= 2
        index += data[col]
    counts = np.bincount(index.astype(np.intp, copy=False), minlength=1 << len(scope))
    rows = counts.reshape(-1, 2)
    totals = rows.sum(axis=1, keepdims=True)
    table = np.divide(rows, totals, out=np.full(rows.shape, 0.5), where=totals > 0)
    return pa, table.reshape((2,) * len(scope))


def global_mle(graph, data):
    columns = binary_data(data, graph)
    return fit_plan(families(graph), columns)


def fit_plan(plan, columns):
    return {v: fit_family(columns, v, pa) for v, pa in plan.items()}


def local_plan(graph, tree, *, cancel=True):
    """Compile induced families for clusters and separators (Algorithm 3).

    For each variable, root its connected subtree at a cluster covering its
    full family. Every other occurrence has exactly the parents found in the
    separator towards this root. On common data their CPTs are identical.
    Check the multiset identity before cancelling, including multiplicities.
    """
    full = families(graph)
    if not nx.is_tree(tree) or set().union(*tree) != set(graph):
        raise ValueError("invalid cluster tree or missing variables")
    clusters = list(tree)
    separators = [a & b for a, b in tree.edges]
    groups = []
    net = Counter()
    occurrences = Counter()
    owners = {}
    for i, block in enumerate(clusters + separators):
        group = {}
        sign = 1 if i < len(clusters) else -1
        for v in sorted(block):
            pa = tuple(p for p in full[v] if p in block)
            net[v, pa] += sign
            occurrences[v] += sign
            if sign > 0 and pa == full[v] and v not in owners:
                owners[v] = i
            group[v] = pa
        groups.append(group)
    if (net != Counter(full.items()) or set(owners) != set(full)
            or any(occurrences[v] != 1 for v in full)):
        raise ValueError("family coverage or running intersection failed")
    if cancel:
        groups = [{} for _ in clusters]
        for v, i in owners.items():
            groups[i][v] = full[v]
    return full, [group for group in groups if group], len(clusters)


def merge(full, pieces):
    tables = {}
    for part in pieces:
        for v, (pa, table) in part.items():
            if pa == full[v]:
                tables[v] = (pa, table)
    return {v: tables[v] for v in full}


def local_mle(graph, tree, data):
    full, groups, _ = local_plan(graph, tree)
    columns = binary_data(data, graph)
    return merge(full, (fit_plan(group, columns) for group in groups))
