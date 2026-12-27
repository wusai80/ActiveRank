"""Development CDF probe: ordinal ridge, monotone projection, log-CDF routing.

Probabilities are estimates requiring validation, not calibrated guarantees.
Greedy routing assumes separable log-CDF utility; it has no joint optimality
claim and does not enumerate allocations or use query-time support labels.
"""
import math
import numpy as np

from activeprobe.source_depth_probe import fit_ridge, SOURCES


def monotone_projection(values):
    """Equal-weight PAVA projection onto nondecreasing vectors in[0,1]."""
    blocks=[]
    for v in np.asarray(values,dtype=float):
        assert np.isfinite(v)
        blocks.append([float(v),1])
        while len(blocks)>1 and blocks[-2][0]/blocks[-2][1] > blocks[-1][0]/blocks[-1][1]:
            b=blocks.pop();blocks[-1][0]+=b[0];blocks[-1][1]+=b[1]
    return np.array([min(1,max(0,total/n)) for total,n in blocks for _ in range(n)])


def targets(depths):
    return np.array([[float(d is not None and max(2,d)<=k) for k in range(2,31)] for d in depths])


def fit(x,depths):
    model=fit_ridge(x,targets(depths),alpha=1.0)
    model['n_train']=len(depths)
    return model


def predict(model,x):
    x=np.asarray(x,dtype=float)
    coef=np.asarray(model['coef']).reshape(len(model['mean']),len(model['intercept']))
    raw=(x-np.asarray(model['mean']))/np.asarray(model['scale'])@coef+np.asarray(model['intercept'])
    n=model['n_train'];result=[]
    for row in raw:
        # Same Dirichlet0.5 per feasible-depth bin as the existing statistical
        # baseline. Bins2..30 plus beyond30; source depth1 is charged as2.
        projected=monotone_projection(row)
        smoothed=(n*projected+.5*np.arange(1,30))/(n+15)
        curve=np.concatenate(([0.,0.],smoothed))  # F(0)..F(30)
        assert np.all(np.diff(curve)>=-1e-12) and 0<=curve.min()<=curve.max()<=1
        result.append(curve)
    return np.array(result)


def allocate(curves,capacities,gate=None,budget=30):
    paid=dict.fromkeys(SOURCES,2)
    while sum(paid.values())<budget:
        available=[s for s in SOURCES if paid[s]<min(30,capacities[s])]
        if not available:break
        def gain(s):
            if gate is not None and not gate[s]:return 0.
            k=paid[s]
            return math.log(max(curves[s][k+1],1e-12))-math.log(max(curves[s][k],1e-12))
        chosen=min(available,key=lambda s:(-gain(s),paid[s],s))
        paid[chosen]+=1
    return paid
