"""Existing greedy log-CDF baseline with an explicit initial reading floor."""
import math
from activeprobe.depth_probability import cdf


def statistical_quotas_with_floor(distributions, budget=8, floor=2):
    curves = {source: cdf(p) for source, p in distributions.items()}
    if type(floor) is not int or floor < 1 or any(floor >= len(c) for c in curves.values()):
        raise ValueError('Invalid initial floor')
    if not len(curves) * floor <= budget <= sum(len(c) - 1 for c in curves.values()):
        raise ValueError('Infeasible budget')
    quotas = {source: floor for source in curves}
    for _ in range(budget - sum(quotas.values())):
        eligible = sorted(s for s, c in curves.items() if quotas[s] + 1 < len(c))
        def gain(source):
            k, curve = quotas[source], curves[source]
            return math.log(max(curve[k + 1], 1e-12)) - math.log(max(curve[k], 1e-12))
        chosen = max(eligible, key=lambda source: (gain(source), -quotas[source]))
        quotas[chosen] += 1
    return quotas
