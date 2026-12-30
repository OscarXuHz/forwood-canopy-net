"""仅用本轮内层的逐树概率和对应训练标签拟合可移植解码参数。"""
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from expected import features


def fit(curves, truth, source, kind, comb):
    if set(curves) != set(truth) or not curves:
        raise ValueError("inner keys must exactly match the requested training labels")
    rows, offsets, ys, weights, tops = [], [], [], [], []
    n = len(curves)
    count, hits = 0, 0
    for key in sorted(curves):
        z, p = curves[key]
        r = np.sort(np.asarray(truth[key], float))
        assert len(r) and r[0] >= 0 and np.all(np.isfinite(r))
        x, offset = features(z, p, kind)
        scored = z <= r[-1]+.05+1e-9
        j = np.searchsorted(r, z)
        padded = np.r_[-np.inf, r, np.inf]
        target = np.minimum(z-padded[j], padded[j+1]-z) <= .05+1e-9
        rows.append(x[scored])
        offsets.append(offset[scored])
        ys.append(target[scored].astype(float))
        weights.append(np.full(scored.sum(), 1./(n*scored.sum())))
        tops.append(float(np.clip(r[-1]/max(.1, z[-1]), .01, 1.)))
        count += len(r)
        hits += int(target.sum())
    x, offset, y, weight = map(np.concatenate, (rows, offsets, ys, weights))
    mu = np.average(x, axis=0, weights=weight)
    scale = np.maximum(.02, np.sqrt(np.average((x-mu)**2, axis=0, weights=weight)))
    mu[0], scale[0] = 0., 1.
    design = (x-mu)/scale
    ridge = .0015*(1.+10./n)
    def cost(beta):
        a = offset+design@beta
        reg = ridge*beta
        reg[0] = 0
        val = np.dot(weight, np.logaddexp(0., a)-a*y)+.5*np.dot(beta, reg)
        grad = design.T@(weight*(expit(a)-y))+reg
        return val, grad
    opt = minimize(cost, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True,
                   options=dict(maxiter=400, gtol=1e-8, ftol=1e-13))
    assert opt.success, opt.message
    beta = opt.x/scale
    beta[0] -= np.dot(beta, mu)
    return dict(version=1, source=source, kind=kind, n=n, beta=beta.tolist(), ridge=ridge,
                corr=float(np.clip(10.*count/max(1, hits), .90, 1.25)),
                tops=np.quantile(tops, (np.arange(7)+.5)/7).tolist(), comb=list(comb))


def aggregate(models, deployment_comb):
    assert len({(m['source'], m['kind']) for m in models}) == 1
    mean = lambda k: np.mean([m[k] for m in models], axis=0).tolist()
    return dict(version=1, source=models[0]['source'], kind=models[0]['kind'],
                beta=mean('beta'), corr=mean('corr'), tops=mean('tops'),
                comb=list(deployment_comb), contributors=len(models))
