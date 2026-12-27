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
    """Split a conditional product into two matrices for each output block.

    Prefix variables are fixed per block, so shared prefix axes do not link
    tail components. A queried hub can likewise be shared as a matrix batch
    axis: retain both its states in the output, summing only hidden axes.
    """
    hidden = tuple(sorted(set().union(*(f.axes for f in factors)) - set(query)))
    if len(hidden) > 3 or len(tail) < 12:
        return None

    def components(conditioned):
        graph = nx.Graph()
        graph.add_nodes_from(v for v in tail if v not in conditioned)
        for f in factors:
            part = [v for v in f.axes if v in graph]
            if len(part) > 1:
                # A factor induces a clique. A star suffices for connectivity.
                graph.add_edges_from((part[0], v) for v in part[1:])
        return sorted(nx.connected_components(graph), key=len, reverse=True)

    shared = ()
    groups = components(shared)
    if len(groups[0]) > (len(tail) + 1) // 2:
        # Condition on a high-incidence output variable only if this actually
        # disconnects its component. Rebuild to preserve within-factor edges.
        hub = max((v for v in tail if v in groups[0]),
                  key=lambda v: sum(v in f.axes for f in factors))
        candidate = components((hub,))
        if len(candidate) > len(groups):
            shared, groups = (hub,), candidate
    left, right = set(), set()
    for group in groups:
        side = left if len(left) <= len(right) else right
        side.update(group)
    if not right:
        return None

    # Prefix axes may appear on both sides. Only store prefixes actually used
    # by the assigned factors. Assign prefix-only and hidden-only factors once.
    first, second = [], []
    for f in factors:
        (first if right.isdisjoint(f.axes) else second).append(f)

    def layout(side, parts):
        used = set().union(*(f.axes for f in parts))
        front = tuple(v for v in prefix if v in used)
        back = tuple(v for v in tail if v in side)
        return front, back

    la, lb = layout(left, first), layout(right, second)
    if max(len(front) + len(back) for front, back in (la, lb)) + len(shared) + len(hidden) > 18:
        return None

    def matrix(parts, layout):
        front, back = layout
        axes = front + shared + hidden + back
        shape = (2,) * (len(front) + len(shared)) + (2**len(hidden), 2**len(back))
        return np.ascontiguousarray(multiply(parts, axes).values).reshape(shape)

    a, b = matrix(first, la), matrix(second, lb)
    joined = shared + la[1] + lb[1]
    perm = tuple(joined.index(v) for v in tail)

    def contract(fixed):
        x = a[tuple(fixed[v] for v in la[0])]
        y = b[tuple(fixed[v] for v in lb[0])]
        if hidden:
            values = x.swapaxes(-1, -2) @ y
        else:
            values = x[..., 0, :, None] * y[..., 0, None, :]
        return values.reshape((2,) * len(tail)).transpose(perm)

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
