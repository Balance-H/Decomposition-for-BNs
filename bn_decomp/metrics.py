"""Figure 3 distances for binary Bayesian networks with matching families."""

from math import log, log1p, sqrt

import numpy as np

from .discrete import sample


def _prepare(truth, learned):
    """Align family axes and index every factor incident to each Gibbs update."""
    if not truth or truth.keys() != learned.keys():
        raise ValueError("models must have the same nonempty set of nodes")
    incident = {node: [] for node in truth}
    families, log_p, log_q = [], [], []
    for i, (node, (parents, p)) in enumerate(truth.items()):
        other, q = learned[node]
        if set(parents) != set(other):
            raise ValueError(f"parent mismatch for {node}")
        family = (*parents, node)
        if parents != other:
            q = q.transpose(*(other.index(v) for v in parents), len(parents))
        with np.errstate(divide="ignore"):
            log_p.append(np.log(p.ravel().astype(float, copy=False)))
            log_q.append(np.log(q.ravel().astype(float, copy=False)))
        families.append(family)
        for bit, v in enumerate(reversed(family)):
            incident[v].append((i, 1 << bit))
    return families, tuple(incident.values()), log_p, log_q


def _gibbs(states, logs, families, incident, draws, sweeps, rng):
    """Run independent stationary chains. Each code indexes one flattened CPT."""
    codes = []
    for family in families:
        code = np.zeros(draws, dtype=np.intp)
        for node in family:
            code <<= 1
            code |= states[node]
        codes.append(code)

    # Each chain starts in support. A zero-probability alternative therefore
    # has log odds -inf and is never selected, even for deterministic CPTs.
    for _ in range(sweeps):
        for factors in incident:
            odds = np.zeros(draws)
            for i, mask in factors:
                code = codes[i]
                odds += logs[i][code ^ mask] - logs[i][code]
            with np.errstate(over="ignore"):
                flip = rng.random(draws) < 1.0 / (1.0 + np.exp(-odds))
            for i, mask in factors:
                codes[i] ^= flip * mask
    return codes


def discrete_metrics(truth, learned, rng, draws=2048, sweeps=1):
    """Estimate KL(learned || truth), H, H² and Bhattacharyya distance in nats.

    For each model, "draws" counts independent forward initializations and
    "sweeps" counts full Gibbs scans per chain. Only the final states are used.
    Stationary starts avoid burn-in even with disconnected modes.
    The KL estimate can be negative due to Monte Carlo noise. Its standard
    error is for the conditional comparison of these two fixed networks.
    As with any finite sample, rare support violations may go undetected.

    Estimate the Bhattacharyya coefficient BC = sum sqrt(p*q) by stratifying
    an equal mixture of p and q. The bounded weight 2*sqrt(p*q)/(p+q) avoids
    invalid square roots and allows zero probabilities without smoothing.
    H and -log(BC) are plug-in estimates, not unbiased estimators.
    """
    if not isinstance(draws, (int, np.integer)) or draws < 2:
        raise ValueError("draws must be at least two per model")
    if not isinstance(sweeps, (int, np.integer)) or sweeps < 1:
        raise ValueError("at least one full Gibbs sweep is required")
    # sample validates binary CPTs and topology before any factor indexing.
    start_p = sample(truth, draws, rng)
    start_q = sample(learned, draws, rng)
    families, incident, p, q = _prepare(truth, learned)
    x = _gibbs(start_p, p, families, incident, draws, sweeps, rng)
    y = _gibbs(start_q, q, families, incident, draws, sweeps, rng)
    log_ratio = np.zeros(2 * draws)
    for lp, lq, u, v in zip(p, q, x, y):
        # Cells impossible under both models are unreachable from either one.
        diff = np.subtract(lq, lp, out=np.zeros_like(lp), where=np.isfinite(lp) | np.isfinite(lq))
        log_ratio[:draws] += diff[u]
        log_ratio[draws:] += diff[v]

    kl_samples = log_ratio[draws:]
    kl = float(kl_samples.mean())
    kl_se = float(kl_samples.std(ddof=1) / sqrt(draws)) if np.isfinite(kl) else float("inf")

    # Evaluate 1 - BC directly for nearby distributions to preserve precision.
    a = -0.5 * np.abs(log_ratio)
    h2 = float(np.mean(np.expm1(a) ** 2 / (1.0 + np.exp(2 * a))))
    if h2 < 0.5:
        bd = -log1p(-h2)
    else:
        # Stable even when the two supports overlap only at tiny weights.
        log_weights = log(2.0) + a - np.log1p(np.exp(2 * a))
        bd = float(log(2 * draws) - np.logaddexp.reduce(log_weights))
    return dict(kl=kl, kl_se=kl_se, hellinger=sqrt(h2), hellinger2=h2, bhattacharyya=bd)
