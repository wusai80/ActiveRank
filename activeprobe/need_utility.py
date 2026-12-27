"""A small, uncalibrated need-coverage utility model and local budget optimizer.

No quota-grid enumeration or access to answers/support annotations. Sigmoid
coverage permits rising then falling marginal returns. A conjunction term models
complementarity; noisy-OR models overlapping contributions to the same need.
Neither independence nor global optimality is asserted.
"""
from math import exp, isfinite, prod, sqrt


def number(x):
    return type(x) in (int, float) and isfinite(x)


def validate(model, libraries):
    needs = model['needs']
    assert isinstance(needs, list) and 2 <= len(needs) <= 4
    for i, need in enumerate(needs, 1):
        assert need['id'] == f'N{i}' and isinstance(need['description'], str)
        assert number(need['weight']) and 0 < need['weight'] <= 1
        assert set(need['curves']) == set(libraries)
        for c in need['curves'].values():
            assert set(c) == {'midpoint', 'width', 'ceiling'}
            assert number(c['midpoint']) and 0 <= c['midpoint'] <= 8
            assert number(c['width']) and .35 <= c['width'] <= 4
            assert number(c['ceiling']) and 0 <= c['ceiling'] <= 1
    assert not any(k in model for k in ('quotas', 'selected_ids', 'scores'))
    return model


def sigmoid(x):
    if x >= 0:
        return 1 / (1 + exp(-x))
    e = exp(x)
    return e / (1 + e)


def coverage(curve, depth, maximum=8):
    """Return estimated prefix coverage and derivative, exactly0 at depth0."""
    m, w, cap = (curve[k] for k in ('midpoint', 'width', 'ceiling'))
    lo, hi = sigmoid(-m/w), sigmoid((maximum-m)/w)
    s = sigmoid((depth-m)/w)
    scale = cap / (hi-lo)
    return scale*(s-lo), scale*s*(1-s)/w


def utility_gradient(model, libraries, depths):
    probabilities, derivatives = [], []
    weights = [n['weight'] for n in model['needs']]
    total = sum(weights)
    for need in model['needs']:
        parts = [coverage(need['curves'][lib], k) for lib,k in zip(libraries, depths)]
        p = 1 - prod(1-c for c,_ in parts)
        dp = [parts[i][1]*prod(1-parts[j][0] for j in range(len(parts)) if j != i) for i in range(len(parts))]
        probabilities.append(p)
        derivatives.append(dp)
    value = .5*sum(w*p for w,p in zip(weights,probabilities))/total + .5*prod(probabilities)
    gradient = []
    for i in range(len(libraries)):
        additive = sum(w*dp[i] for w,dp in zip(weights,derivatives))/total
        joint = sum(derivatives[j][i]*prod(probabilities[t] for t in range(len(probabilities)) if t != j) for j in range(len(probabilities)))
        gradient.append(.5*additive + .5*joint)
    return value, gradient, probabilities


def project_simplex(values, budget):
    """Euclidean projection onto nonnegative depths summing to budget."""
    ordered = sorted(values, reverse=True)
    acc, theta = 0., 0.
    for j,v in enumerate(ordered,1):
        acc += v
        candidate = (acc-budget)/j
        if v > candidate:
            theta = candidate
    return [max(v-theta,0.) for v in values]


def allocate(model, libraries, budget=8, max_iterations=120):
    """Single-start projected ascent plus marginal-gain rounding.

    Every step uses the abstract utility, not another model call. This is a local
    heuristic for a nonconcave objective, not an exhaustive/global solver.
    """
    validate(model,libraries)
    assert type(budget) is int and 1 <= budget <= 8 and len(libraries) >= 1
    depths = [budget/len(libraries)]*len(libraries)
    objective_calls = 0
    trace = []
    for iteration in range(max_iterations):
        value, gradient, _ = utility_gradient(model,libraries,depths)
        objective_calls += 1
        # A bounded trust step prevents jumping straight over a narrow transition.
        norm = sqrt(sum(g*g for g in gradient))
        if norm < 1e-12: break
        step = 1./norm
        moved = False
        for _ in range(12):
            proposal = project_simplex([k+step*g for k,g in zip(depths,gradient)],budget)
            score,_,_ = utility_gradient(model,libraries,proposal)
            objective_calls += 1
            if score >= value + 1e-12:
                delta = max(abs(a-b) for a,b in zip(proposal,depths))
                depths = proposal
                moved = True
                trace.append({'iteration':iteration,'utility':score,'depths':dict(zip(libraries,depths))})
                break
            step *= .5
        if not moved or delta < 1e-6: break
    integer = [max(0,int(k)) for k in depths]
    assert sum(integer) <= budget
    rounding = []
    while sum(integer) < budget:
        base,_,_ = utility_gradient(model,libraries,integer)
        objective_calls += 1
        gains = []
        for i,lib in enumerate(libraries):
            candidate = integer.copy();candidate[i] += 1
            value,_,_ = utility_gradient(model,libraries,candidate)
            objective_calls += 1
            gains.append((value-base,lib,i))
        gain,lib,i = sorted(gains,key=lambda x:(-x[0],x[1]))[0]
        integer[i] += 1
        rounding.append({'library':lib,'conditional_gain':gain})
    score,_,probabilities = utility_gradient(model,libraries,integer)
    assert sum(integer)==budget and all(type(x) is int and x>=0 for x in integer)
    return {'quotas':dict(zip(libraries,integer)),'continuous_depths':dict(zip(libraries,depths)),
            'predicted_utility':score,'predicted_need_coverage':dict(zip([n['id'] for n in model['needs']],probabilities)),
            'iterations':len(trace),'objective_evaluations':objective_calls+1,'optimization_trace':trace,'rounding':rounding,
            'solver':'single-start projected ascent and conditional marginal-gain rounding; no quota-grid enumeration'}
