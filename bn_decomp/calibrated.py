"""Exact subtree queries for a calibrated decomposition with small binary bags."""

from .factor import eliminate, multiply


class CalibratedPlan:
    """Compile fixed model quantities, never queries or evidence values.

    Root the tree once. Every connected subtree has a unique highest bag.
    Its calibrated marginal, times the downward conditionals for its edges,
    gives the joint on that subtree even when the global root is absent.
    """

    @classmethod
    def compile(cls, tree, edges, potentials, messages):
        # The ordinary factored path does not need a dense table per bag.
        # Bound each new table to 2 MiB and all beliefs together to 8 MiB.
        if max(map(len, tree)) > 18 or sum(1 << len(c) for c in tree) > 1 << 20:
            return None
        return cls(tree, edges, potentials, messages)

    def __init__(self, tree, edges, potentials, messages):
        variables = sorted(set().union(*tree))
        self.bit = {v: 1 << i for i, v in enumerate(variables)}
        all_bits = (1 << len(variables)) - 1
        scopes = {c: sum(self.bit[v] for v in c) for c in sorted(tree, key=len)}
        self.scopes = tuple(scopes.items())

        # Running intersection implies that the only variables occurring
        # on both sides of an edge are exactly those in its separator.
        below = scopes.copy()
        for p, c in reversed(edges):
            below[p] |= below[c]
        self.cuts = [(p, c, p & c, below[c] & ~scopes[p], all_bits ^ below[c])
                     for p, c in edges]

        self.beliefs = {}
        self.conditionals = {}
        self.interfaces = {}
        for c in tree:
            incoming = [messages[n, c] for n in tree[c]]
            # Put frequently shared axes first, before expanding large products.
            axes = sorted(c, key=lambda v: (-sum(v in n for n in tree[c]), v))
            self.beliefs[c] = multiply(potentials[c] + incoming, axes)
        for p, c in edges:
            belief = self.beliefs[c]
            self.conditionals[c] = belief.divide(belief.marginal(c & p))
        for c in tree:
            if len(c) > 10:
                boundary = frozenset().union(*(c & n for n in tree[c]))
                if len(boundary) < len(c):
                    # If this bag only connects branches, its private variables
                    # can be summed out once for all subsequent queries.
                    for table in (self.beliefs, self.conditionals):
                        if c in table:
                            self.interfaces[table[c]] = table[c].marginal(boundary)

    def _project(self, table, keep, evidence):
        small = self.interfaces.get(table)
        if small is not None and keep.issubset(small.axes):
            table = small
        if len(keep) < len(table.axes):
            table = table.marginal(keep)
        return table.restrict(evidence) if evidence else table

    def collect(self, query, evidence):
        requested = set(query)
        required = requested | evidence.keys()
        mask = sum(self.bit[v] for v in required)
        # An edge is indispensable precisely when both sides contain a
        # required variable outside the separator. The cuts are in BFS order.
        active = [(p, c, s) for p, c, s, left, right in self.cuts
                  if mask & left and mask & right]
        if not active:
            root = next(c for c, scope in self.scopes if mask & scope == mask)
            return [self._project(self.beliefs[root], required, evidence)]

        root = active[0][0]
        keep = {root: required & root}
        for p, c, sep in active:
            keep[p].update(sep)
            keep[c] = (required & c) | sep
        buckets = {}
        for c, needed in keep.items():
            table = self.beliefs[c] if c == root else self.conditionals[c]
            buckets[c] = [self._project(table, needed, evidence)]

        for p, c, sep in reversed(active):
            parts = buckets.pop(c)
            # Leaves have already been marginalized to the requested axes
            # and the parent separator. Only internal nodes need elimination.
            if len(parts) > 1:
                parts = eliminate(parts, requested | sep, limit=16)
            buckets[p].extend(parts)
        return eliminate(buckets[root], requested, limit=16)
