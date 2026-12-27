"""Paired, query-only timing with the same model, axis order and block size."""
from functools import lru_cache
from time import perf_counter

import numpy as np

from bn_decomp.baselines import BeliefPropagation, Lossless
from bn_decomp.discrete import global_mle, local_mle, random_model, sample
from bn_decomp.inference import Decomposition
from bn_decomp.tree import build_tree


@lru_cache(maxsize=1)
def prepare(graph, tree, n, master, size):
    model_seed = int(np.random.SeedSequence([master, 4, size]).generate_state(1, dtype=np.uint64)[0])
    rng = np.random.default_rng(model_seed)
    truth = random_model(graph, rng)
    data = sample(truth, n, rng)
    local = local_mle(graph, tree, data)
    direct = global_mle(graph, data)
    for v in direct:
        if local[v][0] != direct[v][0] or not np.array_equal(local[v][1], direct[v][1]):
            raise ArithmeticError("different MLEs")
    jt = build_tree(graph, convex=False)
    reference = BeliefPropagation(jt, truth)
    engines, setup = {}, dict(model_seed=model_seed)
    for name, method, structure, model in (
        ("decom", Decomposition, tree, local),
        ("lossless", Lossless, jt, direct),
        ("bp", BeliefPropagation, jt, direct),
    ):
        start = perf_counter()
        engines[name] = method(structure, model)
        setup[name + "_init_s"] = perf_counter() - start
    return reference, engines, setup


def compare(graph, tree, spec, master, task, rng):
    size = task["size"]
    truth, engines, setup = prepare(graph, tree, spec["n"], master, size)
    query = tuple(str(v) for v in rng.choice(list(graph), size, replace=False))
    order = list(engines)
    offset = task["rep"] % len(order)
    order = order[offset:] + order[:offset]
    streams = {name: engines[name].joint_blocks(query) for name in order}
    elapsed = dict.fromkeys(order, 0.0)
    squared = dict.fromkeys(order, 0.0)
    mass = dict.fromkeys(order, 0.0)
    discrepancy = 0.0
    cells = 0
    target_mass = 0.0
    for target in truth.joint_blocks(query):
        if not np.isfinite(target).all() or target.min() < 0:
            raise ArithmeticError('invalid reference joint')
        target_mass += float(target.sum())
        cells += target.size
        outputs = {}
        for name in order:
            start = perf_counter()
            outputs[name] = next(streams[name])
            elapsed[name] += perf_counter() - start
        for name, result in outputs.items():
            if result.shape != target.shape or result.min() < 0 or not np.isfinite(result).all():
                raise ArithmeticError(f"invalid marginal for {name}")
            mass[name] += float(result.sum())
            difference = result - target
            squared[name] += float(np.sum(difference * difference))
            if name != "decom":
                discrepancy = max(discrepancy, float(np.max(np.abs(result - outputs["decom"]))))
        del outputs
    if (cells != 2**size or abs(target_mass - 1) > 1e-10 or discrepancy > 1e-11
            or any(abs(s - 1) > 1e-10 for s in mass.values())):
        raise ArithmeticError(f"joint mismatch: {cells}, {mass}, {discrepancy}")
    row = dict(setup, query=" ".join(query), first=order[0], max_abs_diff=discrepancy)
    for name in engines:
        row[name + "_s"] = elapsed[name]
        row[name + "_mse"] = squared[name] / cells
        row[name + "_rmse"] = (squared[name] / cells)**0.5
    return row
