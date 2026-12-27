"""Paired Table II. One generating model, dataset and set of engines per dimension."""

from time import perf_counter

import numpy as np

from bn_decomp import baselines, discrete, inference, tree


_WIDTH = 19  # v2.0.0 block width, identical for all six arms.
_ARMS = tuple(f"{version}_{method}" for version in ("old", "new")
              for method in ("decom", "lossless", "bp"))


def _order(index):
    # Balanced Latin square. Each arm occupies each position once and follows
    # each other arm once in every six successive queries.
    return tuple(_ARMS[(index + step) % 6] for step in (0, 1, 5, 2, 4, 3))


def _check_block(block, shape, name):
    if (not isinstance(block, np.ndarray) or block.shape != shape
            or not np.isfinite(block).all() or block.min() < 0):
        raise ArithmeticError(f"invalid joint block for {name}")
    return float(block.sum())


def _score(target, outputs, mass, squared):
    # The pointwise range bounds every pair of methods, even for tiny cells.
    low = high = None
    for name, result in outputs.items():
        mass[name] += _check_block(result, target.shape, name)
        delta = result - target
        np.square(delta, out=delta)
        squared[name] += float(delta.sum())
        if low is None:
            low, high = result.copy(), result.copy()
        else:
            np.minimum(low, result, out=low)
            np.maximum(high, result, out=high)
    if np.any((low == 0) != (high == 0)):
        raise ArithmeticError("different fitted probability supports")
    return float((high - low).max())


class TableGroup:
    """Set up each version and method independently on the same v2.0.0 input."""

    def __init__(self, graph, spec, master, size, old):
        self.nodes = list(graph)
        self.size = size
        self.model_seed = int(np.random.SeedSequence([master, 4, size]).generate_state(
            1, dtype=np.uint64)[0])
        rng = np.random.default_rng(self.model_seed)
        truth = old.discrete.random_model(graph, rng)
        data = old.discrete.sample(truth, spec["n"], rng)
        for column in data.values():
            column.flags.writeable = False

        self.setup = {}
        self.engines = {}
        self.offset = spec.get("dimensions", [size]).index(size)
        fitted = {}
        for name in _order(self.offset):
            version, method = name.split("_")
            trees, fit, local, baseline = ((old.tree, old.discrete, old.inference, old.baselines)
                                           if version == "old" else (tree, discrete, inference, baselines))
            engine = {"decom": local.Decomposition, "lossless": baseline.Lossless,
                      "bp": baseline.BeliefPropagation}[method]
            is_local = method == "decom"
            start = perf_counter()
            structure = trees.build_tree(graph, convex=is_local)
            built = perf_counter()
            model = (fit.local_mle(graph, structure, data) if is_local
                     else fit.global_mle(graph, data))
            learned = perf_counter()
            self.engines[name] = engine(structure, model)
            ready = perf_counter()
            self.setup[name + "_tree_s"] = built - start
            self.setup[name + "_fit_s"] = learned - built
            self.setup[name + "_init_s"] = ready - learned
            self.setup[name + "_setup_s"] = ready - start
            fitted[name] = model

        expected = fitted["old_bp"]
        for name, model in fitted.items():
            if model.keys() != expected.keys() or any(
                model[v][0] != parents or not np.array_equal(model[v][1], table)
                for v, (parents, table) in expected.items()
            ):
                raise ArithmeticError(f"different fitted CPTs for {name}")

        # Truth is independent of all fitted arms and outside their timers.
        self.truth = old.baselines.BeliefPropagation(old.tree.build_tree(graph, convex=False), truth)

    def run(self, task):
        if task["size"] != self.size:
            raise ValueError("query dimension does not match prepared model")
        rng = np.random.default_rng(task["seed"])
        query = tuple(str(v) for v in rng.choice(self.nodes, self.size, replace=False))
        order = _order(self.offset + task["rep"])
        mass = dict.fromkeys(order, 0.0)
        squared = dict.fromkeys(order, 0.0)
        elapsed, streams = {}, {}
        for name in order:
            start = perf_counter()
            streams[name] = iter(self.engines[name].joint_blocks(query, width=_WIDTH))
            elapsed[name] = perf_counter() - start

        end = object()
        cells = 0
        discrepancy = target_mass = 0.0
        shape = (2,) * min(self.size, _WIDTH)
        for target in self.truth.joint_blocks(query, width=_WIDTH):
            target_mass += _check_block(target, shape, "truth")
            cells += target.size
            outputs = {}
            for name in order:
                start = perf_counter()
                outputs[name] = next(streams[name], end)
                elapsed[name] += perf_counter() - start
                if outputs[name] is end:
                    raise ArithmeticError(f"missing joint block for {name}")
            discrepancy = max(discrepancy, _score(target, outputs, mass, squared))
            del outputs

        for name in order:
            start = perf_counter()
            extra = next(streams[name], end)
            elapsed[name] += perf_counter() - start
            if extra is not end:
                raise ArithmeticError(f"extra joint block for {name}")
        if (cells != 2**self.size or abs(target_mass - 1) > 1e-10 or discrepancy > 1e-11
                or any(abs(value - 1) > 1e-10 for value in mass.values())):
            raise ArithmeticError(f"joint mismatch: {cells}, {target_mass}, {mass}, {discrepancy}")

        row = dict(model_seed=self.model_seed, query=" ".join(query),
                   first=order[0], max_abs_diff=discrepancy)
        for name in _ARMS:
            row[name + "_s"] = elapsed[name]
            row[name + "_mse"] = squared[name] / cells
            row[name + "_rmse"] = (squared[name] / cells)**0.5
        return row
