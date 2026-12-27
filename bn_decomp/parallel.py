"""Persistent, load-balanced counting for complete binary observations."""
from concurrent.futures import ThreadPoolExecutor
from ctypes import CDLL, c_int, c_size_t, c_void_p
from functools import lru_cache
from threading import Barrier

import numpy as np

from .build_counts import LIBRARY


@lru_cache(maxsize=1)
def _counter():
    if not LIBRARY.is_file():
        return None
    fn = CDLL(str(LIBRARY)).count_families
    fn.argtypes = [c_size_t, c_size_t, c_void_p, c_void_p, c_void_p]
    fn.restype = c_int
    return fn


def _batch(full, nodes):
    scopes = tuple(full[v] + (v,) for v in nodes)
    widths = np.frombuffer(bytes(len(s) for s in scopes), dtype=np.uint8)
    if not np.all((widths > 0) & (widths <= 30)):
        raise ValueError("binary family width must be 1..30")
    cells = sum(1 << len(s) for s in scopes)
    return scopes, widths, cells


def _count(batch, columns, kernel):
    scopes, widths, cells = batch
    counts = np.zeros(cells, dtype=np.uint64)
    if kernel is not None:
        ptrs = np.array([columns[v].ctypes.data for scope in scopes for v in scope],
                        dtype=np.uintp)
        n = len(columns[scopes[0][0]])
        if kernel(n, len(scopes), widths.ctypes.data, ptrs.ctypes.data, counts.ctypes.data):
            raise ValueError("invalid count batch")
    else:
        offset = 0
        for scope in scopes:
            k = 1 << len(scope)
            index = columns[scope[0]].astype(np.min_scalar_type(k-1), copy=True)
            for v in scope[1:]:
                index *= 2
                index += columns[v]
            counts[offset:offset+k] = np.bincount(index.astype(np.intp, copy=False), minlength=k)
            offset += k
    return scopes, counts


def _tables(counts):
    rows = counts.reshape(-1, 2)
    totals = rows.sum(axis=1, keepdims=True)
    return np.divide(rows, totals, out=np.full(rows.shape, .5), where=totals > 0)


class ParallelMLE:
    """Prepare once per structure. Each fit accepts validated binary_data columns.

    Each complete family is owned by a cluster containing that family.
    Project its integer counts, before normalization, to every distinct
    induced family required by the clusters and separators. Equal scopes
    share a table. Multiplicities remain in the original plan.
    """

    def __init__(self, plan, limit, *, native=None):
        self.full, groups, block_count = plan
        self.kernel = None if native is False else _counter()
        if native and self.kernel is None:
            raise RuntimeError("build the optional kernel with python -m bn_decomp.build_counts")
        self.backend = "c" if self.kernel else "numpy"
        self.workers = min(limit, block_count, len(self.full))
        if not 1 <= self.workers <= 9:
            raise ValueError("expected 1..9 workers")
        self.projections = {}
        self.owners = {}
        for i, group in enumerate(groups):
            for v, pa in group.items():
                if pa == self.full[v]:
                    self.owners.setdefault(v, i)
                else:
                    self.projections[v, pa] = tuple(i for i, p in enumerate(self.full[v]) if p not in pa)

        if self.owners.keys() != self.full.keys():
            raise ValueError("plan omits a complete family")

        def cost(v):
            return 1 + len(self.full[v])

        batches = [[] for _ in range(self.workers)]
        costs = [0] * self.workers
        for v in sorted(self.full, key=cost, reverse=True):
            i = costs.index(min(costs))
            batches[i].append(v)
            costs[i] += cost(v)
        self.batches = [_batch(self.full, batch) for batch in batches]
        self.local_tables = {}

    def __enter__(self):
        if self.workers > 1:
            self.pool = ThreadPoolExecutor(self.workers)
            ready = Barrier(self.workers)
            try:
                jobs = [self.pool.submit(ready.wait) for _ in self.batches]
                for job in jobs:
                    job.result()
            except BaseException:
                ready.abort()
                self.pool.shutdown(cancel_futures=True)
                raise
        return self

    def __exit__(self, *args):
        if self.workers > 1:
            self.pool.shutdown()

    def fit(self, columns):
        """Public entry point, including validation. Input arrays remain unmodified."""
        from .discrete import binary_data
        return self._fit_validated(binary_data(columns, self.full))

    def _fit_validated(self, columns):
        """Use only on binary_data output, never mutate it during a fit."""
        # Keep array owners alive across GIL-free calls and pin read-only views.
        data = {}
        n = None
        for v in self.full:
            a = columns[v]
            if (a.ndim != 1 or a.dtype != np.uint8 or not a.flags.c_contiguous
                    or not a.size or (n is not None and n != len(a))):
                raise ValueError("use binary_data to validate columns before fit")
            n = len(a)
            data[v] = a.view()
            data[v].flags.writeable = False

        if self.workers == 1:
            results = [_count(self.batches[0], data, self.kernel)]
        else:
            jobs = [self.pool.submit(_count, batch, data, self.kernel) for batch in self.batches]
            results = [job.result() for job in jobs]

        raw, tables = {}, {}
        for scopes, counts in results:
            values = _tables(counts)
            start = 0
            for scope in scopes:
                v = scope[-1]
                shape = (2,) * len(scope)
                end = start + (1 << (len(scope)-1))
                raw[v] = counts[2*start:2*end].reshape(shape)
                tables[v, self.full[v]] = values[start:end].reshape(shape)
                start = end
        for (v, pa), drop in self.projections.items():
            marginal = raw[v].sum(axis=drop)
            tables[v, pa] = _tables(marginal).reshape(marginal.shape)
        self.local_tables = tables
        return {v: (pa, tables[v, pa]) for v, pa in self.full.items()}


def serial_plan(full, *, native=None):
    """Same validation, count kernel, normalization and output, one batch."""
    return ParallelMLE((full, [full], 1), 1, native=native)
