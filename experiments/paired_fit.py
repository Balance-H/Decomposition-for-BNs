"""Paired binary learning. Both arms in a version use the same counting kernel."""
from time import perf_counter

import numpy as np

from bn_decomp import discrete, tree
from bn_decomp.parallel import ParallelMLE, serial_plan


class FitGroup:
    def __init__(self, graph, spec, old):
        self.graph = graph
        self.old = old
        self.setup = {}
        for prefix, graphs, fit in (("old", old.tree, old.discrete), ("new", tree, discrete)):
            start = perf_counter()
            full = fit.families(graph)
            if prefix == "new":
                self.serial = serial_plan(full)
            else:
                self.full = full
            self.setup[prefix + "_global_setup_s"] = perf_counter() - start

            start = perf_counter()
            structure = graphs.build_tree(graph)
            built = perf_counter()
            plan = fit.local_plan(graph, structure, cancel=False)
            if prefix == "old":
                self.previous = old.parallel.ParallelMLE(plan, spec["workers"])
            else:
                self.parallel = ParallelMLE(plan, spec["workers"])
            planned = perf_counter()
            if prefix == "new":
                self.parallel.__enter__()
            ready = perf_counter()
            self.setup[prefix + "_local_tree_s"] = built - start
            self.setup[prefix + "_local_plan_s"] = planned - built
            self.setup[prefix + "_local_start_s"] = ready - planned
            self.setup[prefix + "_local_setup_s"] = ready - start
        self.setup.update(workers=self.parallel.workers, families=len(full),
                          distinct_local=len(full) + len(self.parallel.projections),
                          occurrences=sum(map(len, plan[1])))

    def close(self):
        start = perf_counter()
        self.parallel.__exit__()
        elapsed = perf_counter() - start
        self.setup["new_local_stop_s"] = elapsed
        self.setup["new_local_setup_s"] += elapsed

    def run(self, task):
        rng = np.random.default_rng(task["seed"])
        old = self.old.discrete
        data = old.sample(old.random_model(self.graph, rng), task["size"], rng)
        for column in data.values():
            column.flags.writeable = False
        start = perf_counter()
        columns = old.binary_data(data, self.graph)
        validate_s = perf_counter() - start
        # Alternate global/local as in v2.0.0 and rotate which version runs first.
        order = ["old_global", "old_local", "new_global", "new_local"]
        if task["rep"] % 2:
            order = [order[1], order[0], order[3], order[2]]
        if task["rep"] % 4 >= 2:
            order = order[2:] + order[:2]
        row = dict(validate_s=validate_s, first=order[0])
        results = {}
        for name in order:
            outer = perf_counter()
            if name == "old_local":
                with self.previous:
                    start = perf_counter()
                    model = self.previous.fit(columns)
                    end = perf_counter()
            else:
                start = perf_counter()
                if name == "old_global":
                    model = old.fit_plan(self.full, columns)
                elif name == "new_global":
                    model = self.serial._fit_validated(columns)
                else:
                    model = self.parallel._fit_validated(columns)
                end = perf_counter()
            row[name + "_wall_s"] = perf_counter() - outer + validate_s
            row[name + "_s"] = end - start
            results[name] = model

        for name, model in results.items():
            if tuple(model) != tuple(self.full) or any(
                model[v][0] != pa or not np.array_equal(model[v][1], results["old_global"][v][1])
                for v, pa in self.full.items()
            ):
                raise ArithmeticError(f"unequal complete CPTs in {name}")
        # Check the extra induced CPTs too. This untimed check uses the old
        # direct counts even for parent subsets, separately from projection.
        for v, pa in self.parallel.projections:
            if not np.array_equal(old.fit_family(columns, v, pa)[1], self.parallel.local_tables[v, pa]):
                raise ArithmeticError(f"unequal induced CPT for {v}")
        for prefix in ("old", "new"):
            row[prefix + "_ratio"] = row[prefix + "_global_s"] / row[prefix + "_local_s"]
        return row
