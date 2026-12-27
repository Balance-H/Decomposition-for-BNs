"""Prepare the worker pool outside Figure 2's learning-only timer."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from .discrete import fit_plan, merge


class ParallelMLE:
    def __init__(self, plan, limit):
        self.full, groups, block_count = plan
        self.workers = min(limit, block_count, len(groups))
        if not 1 <= self.workers <= 9:
            raise ValueError("expected 1..9 workers")
        self.batches = [[] for _ in range(self.workers)]
        costs = [0] * self.workers

        def cost(group):
            return sum(1 + len(pa) for pa in group.values())

        for group in sorted(groups, key=cost, reverse=True):
            i = costs.index(min(costs))
            self.batches[i].append(group)
            costs[i] += cost(group)

    def __enter__(self):
        self.pool = ThreadPoolExecutor(self.workers)
        ready = Barrier(self.workers)
        jobs = [self.pool.submit(ready.wait, 30) for _ in self.batches]
        for job in jobs:
            job.result()
        return self

    def __exit__(self, *args):
        self.pool.shutdown()

    def fit(self, columns):
        def run(batch):
            return [fit_plan(group, columns) for group in batch]

        parts = self.pool.map(run, self.batches)
        return merge(self.full, (part for batch in parts for part in batch))
