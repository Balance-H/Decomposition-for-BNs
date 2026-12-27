"""Linear Gaussian networks for Figure 4.

Each node maps to (ordered parents, [intercept, slopes ...], noise variance).
Both data and parameters are keyed by node, so neither column order nor cluster
iteration order determines the joint distribution's axes.
"""

import numpy as np
from scipy.linalg import solve_triangular

from .discrete import families, local_plan


def random_model(graph, rng):
    """Use the pgmpy 1.0.0 convention: |N(0, 0.1²)| is a variance, not a scale."""
    model = {}
    for node, parents in families(graph).items():
        beta = rng.normal(0, 0.1, len(parents) + 1)
        variance = abs(rng.normal(0, 0.1))
        if variance == 0:
            raise ValueError("zero innovation variance")
        model[node] = parents, beta, variance
    return model


def sample(model, n, rng):
    """Draw independent rows by ancestral sampling of the linear equations."""
    if n < 1:
        raise ValueError("positive sample size required")
    data = {}
    for node, (parents, beta, variance) in model.items():
        x = rng.normal(beta[0], np.sqrt(variance), n)
        for parent, slope in zip(parents, beta[1:], strict=True):
            x += slope * data[parent]
        data[node] = x
    return data


def _fit_family(data, node, parents):
    y = data[node]
    if len(y) <= len(parents) + 1:
        raise ValueError(f"insufficient samples for {node}")
    if parents:
        design = np.column_stack([np.ones(len(y)), *(data[v] for v in parents)])
        beta, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
        if rank < design.shape[1]:
            raise ValueError(f"rank deficient regression for {node}")
        residual = y - design @ beta
    else:
        beta = np.array([y.mean()])
        residual = y - beta[0]
    # Gaussian MLE divides by n, including at roots. No variance floor.
    variance = float(residual @ residual / len(y))
    if variance <= 0 or not np.isfinite(variance):
        raise ValueError(f"invalid fitted variance for {node}")
    return parents, beta, variance


def _fit(full, groups, data):
    columns = {v: np.asarray(data[v], dtype=float) for v in full}
    if not columns or len({x.shape for x in columns.values()}) != 1 or any(
        x.ndim != 1 or not np.isfinite(x).all() for x in columns.values()
    ):
        raise ValueError("expected equally sized, finite vectors")
    estimates = {}
    for group in groups:
        for node, parents in group.items():
            estimates[node] = _fit_family(columns, node, parents)
    return {v: estimates[v] for v in full}


def global_mle(graph, data):
    """Fit one regression per family on the full DAG."""
    full = families(graph)
    return _fit(full, [full], data)


def local_mle(graph, tree, data):
    """Use one owning cluster per complete family after separator cancellation."""
    full, groups, _ = local_plan(graph, tree)
    return _fit(full, groups, data)


def joint(model, order=None):
    """Return the mean and covariance, optionally permuted to a requested order."""
    index = {v: i for i, v in enumerate(model)}
    d = len(index)
    system = np.eye(d)
    intercept = np.empty(d)
    variance = np.empty(d)
    for node, (parents, beta, noise) in model.items():
        i = index[node]
        if any(index[p] >= i for p in parents) or noise <= 0:
            raise ValueError("expected topological order and positive variances")
        intercept[i], variance[i] = beta[0], noise
        for p, slope in zip(parents, beta[1:], strict=True):
            system[i, index[p]] = -slope
    transform = solve_triangular(system, np.eye(d), lower=True, unit_diagonal=True)
    mean = transform @ intercept
    root = transform * np.sqrt(variance)
    cov = root @ root.T
    if order is None:
        return mean, cov
    if len(order) != d or set(order) != set(model):
        raise ValueError("order must be a permutation of the nodes")
    axes = [index[v] for v in order]
    return mean[axes], cov[np.ix_(axes, axes)]


def distances(mean_p, cov_p, mean_q, cov_q):
    """KL(P || Q) in nats, reverse KL, H, H², W₂ and W₂² on aligned axes.

    Whiten by Q and rotate to diagonalize P. Hellinger and KL then use
    one-dimensional terms, without determinants or matrix inversion.
    """
    mp, cp, mq, cq = [np.asarray(x, dtype=float) for x in (mean_p, cov_p, mean_q, cov_q)]
    if mp.ndim != 1 or not mp.size or mp.shape != mq.shape or not np.isfinite([mp, mq]).all():
        raise ValueError("expected two finite means of equal dimension")
    for cov in (cp, cq):
        if (cov.shape != (len(mp), len(mp)) or not np.isfinite(cov).all()
                or not np.allclose(cov.T, cov, rtol=1e-12, atol=1e-14)):
            raise ValueError("invalid covariance")
    lp = np.linalg.cholesky(cp)
    lq = np.linalg.cholesky(cq)
    delta = mp - mq
    u, s, _ = np.linalg.svd(solve_triangular(lq, lp, lower=True))
    shift = u.T @ solve_triangular(lq, delta, lower=True)
    if np.any(s <= 0):
        raise ValueError("singular whitened covariance")

    def kl(ratio, offset):
        terms = (ratio - 1) * (ratio + 1) - 2 * np.log(ratio)
        return float((terms.sum() + offset @ offset) / 2)

    # -log(BC) in the whitened basis. expm1 retains accuracy near equality.
    bd = (0.5 * np.log1p((s - 1) ** 2 / (2 * s)) + 0.25 * shift**2 / (1 + s**2)).sum()
    h2 = float(-np.expm1(-bd))

    # Orthogonal Procrustes gives W₂² directly as a sum of squared differences,
    # avoiding subtraction of nearly equal covariance traces.
    left, _, right_t = np.linalg.svd(lq.T @ lp)
    w2 = float(delta @ delta + np.sum((lp - lq @ (left @ right_t)) ** 2))
    return {
        "kl": kl(s, shift),
        "reverse_kl": kl(1 / s, shift / s),
        "hellinger": h2**0.5,
        "hellinger2": h2,
        "wasserstein": w2**0.5,
        "wasserstein2": w2,
        "condition": float(np.linalg.cond(cp)),
    }


def trial(g, tree, n, rng) -> dict[str, float]:
    """Compare the local estimate (P) to its generating distribution (Q)."""
    truth = random_model(g, rng)
    fitted = local_mle(g, tree, sample(truth, n, rng))
    return distances(*joint(fitted, tuple(truth)), *joint(truth))
