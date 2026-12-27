"""Binary sum-product primitives with explicit variable labels."""
from dataclasses import dataclass
from itertools import product

import networkx as nx
import numpy as np


@dataclass(frozen=True, eq=False)
class Factor:
    axes: tuple
    values: np.ndarray

    def __post_init__(self):
        if len(set(self.axes)) != len(self.axes) or self.values.shape != (2,) * len(self.axes):
            raise ValueError("factor axes must be distinct and match its binary shape")

    def align(self, axes):
        """Transpose by variable name before inserting singleton dimensions."""
        order = [self.axes.index(v) for v in axes if v in self.axes]
        shape = tuple(2 if v in self.axes else 1 for v in axes)
        return self.values.transpose(order).reshape(shape)

    def restrict(self, fixed):
        if fixed.keys().isdisjoint(self.axes):
            return self
        index = tuple(fixed.get(v, slice(None)) for v in self.axes)
        return Factor(tuple(v for v in self.axes if v not in fixed), np.asarray(self.values[index]))

    def marginal(self, keep):
        axes = tuple(v for v in self.axes if v in keep)
        drop = tuple(i for i, v in enumerate(self.axes) if v not in keep)
        return Factor(axes, np.asarray(self.values.sum(axis=drop)))

    def divide(self, separator):
        """0/0 has zero mass. Positive mass outside separator support is invalid."""
        d = separator.align(self.axes)
        if np.any((d == 0) & (self.values > 0)):
            raise ValueError("inconsistent separator support")
        return Factor(self.axes, np.divide(self.values, d, out=np.zeros_like(self.values, dtype=float), where=d > 0))


def multiply(factors, axes):
    # Group nearby axes so that large intermediate products are formed last.
    axes = tuple(axes)
    factors = sorted(factors, key=lambda f: max((axes.index(v) for v in f.axes), default=-1))
    result = np.array(1.0)
    for f in factors:
        result = result * f.align(axes)
    return Factor(axes, np.broadcast_to(result, (2,) * len(axes)))


def eliminate(factors, keep, limit=None):
    """Send a factored message, deferring wide sums to the blocked output step."""
    factors = list(factors)
    hidden = set().union(*(f.axes for f in factors)) - set(keep)
    while hidden:
        neighbors = {v: set() for v in hidden}
        for f in factors:
            for v in f.axes:
                if v in neighbors:
                    neighbors[v].update(f.axes)
        v = min(hidden, key=lambda x: (len(neighbors[x]), x))
        if limit and len(neighbors[v]) > limit:
            break
        bucket = [f for f in factors if v in f.axes]
        factors = [f for f in factors if v not in f.axes]
        remaining = tuple(sorted(neighbors[v] - {v}))
        joint = multiply(bucket, (v,) + remaining)
        factors.append(Factor(remaining, np.asarray(joint.values.sum(axis=0))))
        hidden.remove(v)
    return factors


def evaluate(factors, query):
    return multiply(eliminate(factors, query), query)


def _split_product(factors, query, prefix, tail):
    """Factor a wide sum into two matrices when few latent axes remain.

    Conditional on the remaining hidden variables, disconnected components
    of the query can be split between two sides of a matrix product. Compute
    each side once and slice away prefix assignments before multiplication.
    """
    hidden = tuple(sorted(set().union(*(f.axes for f in factors)) - set(query)))
    if len(hidden) > 3 or len(tail) < 12:
        return None
    graph = nx.Graph()
    graph.add_nodes_from(query)
    for f in factors:
        part = [v for v in f.axes if v not in hidden]
        if part:
            graph.add_edges_from((part[0], v) for v in part[1:])
    left, right = set(), set()
    for component in sorted(nx.connected_components(graph), key=len, reverse=True):
        side = left if len(left) <= len(right) else right
        side.update(component)
    if not right or max(len(left), len(right)) + len(hidden) > 18:
        return None

    def matrix(side, parts):
        axes = tuple(v for v in prefix if v in side) + hidden + tuple(v for v in tail if v in side)
        shape = (2,) * len(side.intersection(prefix)) + (2**len(hidden), -1)
        return np.ascontiguousarray(multiply(parts, axes).values).reshape(shape)

    a = matrix(left, [f for f in factors if right.isdisjoint(f.axes)])
    b = matrix(right, [f for f in factors if not right.isdisjoint(f.axes)])
    joined = [v for v in tail if v in left] + [v for v in tail if v in right]
    perm = tuple(joined.index(v) for v in tail)

    def contract(fixed):
        x = a[tuple(fixed[v] for v in prefix if v in left)]
        y = b[tuple(fixed[v] for v in prefix if v in right)]
        return (x.T @ y).reshape((2,) * len(tail)).transpose(perm)
    return contract


def blocks(factors, query, width=19):
    """Yield raw joint probabilities in query order without holding 2**25 outputs."""
    if width < 1:
        raise ValueError("positive block width required")
    prefix, tail = query[:-width], query[-width:]
    contract = _split_product(factors, query, prefix, tail)
    for values in product((0, 1), repeat=len(prefix)):
        fixed = dict(zip(prefix, values))
        if contract is not None:
            yield contract(fixed)
            continue
        partial = [f.restrict(fixed) for f in factors]
        yield evaluate(partial, tail).values
