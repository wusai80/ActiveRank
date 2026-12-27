"""Finite-horizon coverage distributions and ordinary statistical allocation.

Bins1..H represent the minimum prefix containing all annotated support for one
queue; binH+1 means outside that horizon, NOT absence from the source corpus.
"""
import math
import numpy as np


def validate_distribution(probabilities):
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 1 or len(p) < 2 or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError('Invalid depth distribution')
    if not np.isclose(p.sum(), 1, atol=1e-6):
        raise ValueError('Depth probabilities must sum to1')
    return p


def cdf(probabilities):
    p = validate_distribution(probabilities)
    return np.concatenate(([0.], np.cumsum(p[:-1]))).tolist()


def three_states(probabilities, preview=2):
    p = validate_distribution(probabilities)
    if not 0 <= preview <= len(p) - 1:
        raise ValueError('Preview outside horizon')
    return {'sufficient_now': float(p[:preview].sum()),
            'recoverable_within_horizon': float(p[preview:-1].sum()),
            'outside_horizon': float(p[-1])}


def recovery_probability(probabilities, preview, extra):
    """P(complete by n+extra | not complete at n), with bounded depth."""
    p = validate_distribution(probabilities)
    if min(preview, extra) < 0 or preview > len(p) - 1:
        raise ValueError('Invalid depth')
    denominator = float(p[preview:].sum())
    if denominator == 0:
        return None
    return float(p[preview:min(preview + extra, len(p) - 1)].sum()) / denominator


def statistical_quotas(distributions, budget=8):
    """Greedy log-CDF increments; baseline only, not the LLM decision rule.

No enumeration of allocation combinations. Conditional independence and local
marginals are heuristic; there is no global optimality claim.
"""
    curves = {lib: cdf(p) for lib, p in distributions.items()}
    quotas = {lib: 1 for lib in curves}
    if not len(quotas) <= budget <= sum(len(v) - 1 for v in curves.values()):
        raise ValueError('Infeasible budget')
    for _ in range(budget - len(quotas)):
        available = sorted(lib for lib, curve in curves.items() if quotas[lib] + 1 < len(curve))
        def gain(lib):
            k = quotas[lib]
            return math.log(max(curves[lib][k + 1], 1e-12)) - math.log(max(curves[lib][k], 1e-12))
        chosen = max(available, key=lambda lib: (gain(lib), -quotas[lib]))
        quotas[chosen] += 1
    return quotas
