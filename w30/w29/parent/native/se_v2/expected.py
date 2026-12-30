"""K 解码器。仅依赖 NumPy、SciPy 和拟合后的 JSON，不加载训练文件。"""
from pathlib import Path
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import expit, logit

TOL = 1e-12
MODES = ("A", "legacy", "v7")


def features(z, p, kind):
    if kind not in MODES:
        raise ValueError(kind)
    z, p = np.asarray(z, float), np.asarray(p, float)
    if z.ndim != 1 or z.shape != p.shape or z.size < 3 or not np.isfinite(z).all() or z[0] < 0:
        raise ValueError("one finite, ascending grid and one curve required")
    if not (np.allclose(np.diff(z), .01, atol=1e-7, rtol=0) and
            np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))):
        raise ValueError("expected 1 cm steps and finite probabilities")
    h = z / max(z[-1], .1)
    a, b, c, d = (gaussian_filter1d(p, r, mode='nearest') for r in (1.5, 4, 12, 40))
    lp = logit(np.clip(p, .001, .999))
    x = np.stack([np.ones_like(h), lp/3, p, a, b, c, d,
                  a-p, a-b, b-c, c-d, np.abs(np.gradient(a)), np.gradient(a),
                  h, h*h, np.exp(-z/1.5), np.maximum(0, h-.70),
                  (d-p.mean()), np.full_like(h, p.mean()), np.full_like(h, z[-1]/25),
                  a*(1-h), h*(a-b)], axis=1)
    return x, lp if kind == "A" else np.zeros_like(h)


def calibrated(z, p, model):
    x, offset = features(z, p, model["kind"])
    return expit(offset + x @ np.asarray(model['beta']))


def _blur(r):
    # 5 mm 格内质量到每个边界中心 ±5 cm 窗的积分。
    return np.convolve(np.pad(r, (10, 10)), np.ones(20), mode='valid')


def _adjoint(x):
    return np.convolve(np.pad(x, (9, 9)), np.ones(20), mode='valid')


def intensity(z, q):
    # 在窗口积分下求非负的近似逆。固定迭代次数防止小幅波动放大。
    b = .005*np.arange(int(round(z[-1]*200))+2)
    target = np.interp(b, z, q)
    rate = (.5*(target[1:]+target[:-1]) + 1e-6)/20
    denom = _adjoint(np.ones_like(target))
    for _ in range(24):
        ratio = target / np.maximum(_blur(rate), 1e-10)
        rate *= _adjoint(ratio) / denom
        rate = gaussian_filter1d(rate, .63, mode='nearest')
    return b, np.maximum(rate, 1e-12)


def scenarios(b, mass, corr, tops, candidates):
    # 情形中全树共享相位 U。L、R 是窗口端点的累计质量，W 为总量。
    cdf = np.r_[0., np.cumsum(mass)]
    z = np.asarray(candidates)
    lo = np.interp(np.round(z-.05, 9), b, cdf)
    hi = np.interp(np.round(z+.05, 9), b, cdf)
    for top in tops:
        t = np.interp(np.clip(top*b[-1]+.30, .10, b[-1]), b, cdf)
        for g in (.88, 1., 1.12):
            total = max(1., float(t*corr*g))
            yield np.minimum(lo/t, 1.)*total, np.minimum(hi/t, 1.)*total, total


def _arc_sum(l, r, edges):
    # 事件 [l,r) 含某个 U+j。长度至少 1 时，多个真值也只计一次。
    partial = r-l < 1.
    a, b = l[partial], r[partial]
    delta = np.zeros(len(edges), dtype=np.int64)
    delta[0] = len(l)-len(a) + int(np.sum(np.floor(b)-np.floor(a)))
    np.add.at(delta, np.searchsorted(edges, a % 1), 1)
    np.add.at(delta, np.searchsorted(edges, b % 1), -1)
    return np.cumsum(delta[:-1])


def _states(l, r, w, selected):
    a, b = l[selected], r[selected]
    edges = np.unique(np.r_[0., 1., w % 1., a % 1., b % 1.])
    tp = _arc_sum(a, b, edges)
    k = _arc_sum(a, np.full_like(a, w), edges)
    n = int(w) + (edges[:-1] < w % 1.).astype(int)
    assert np.all((tp >= 0) & (tp <= k) & (tp <= n) & (n >= 1))
    return edges, tp, n+k


def _integrate(edges, values, l, r):
    y = np.r_[0., np.cumsum(np.diff(edges)*values)]
    return np.where(r-l >= 1., y[-1], (np.floor(r)-np.floor(l))*y[-1]
                    + np.interp(r % 1., edges, y) - np.interp(l % 1., edges, y))


def objective(law, selected, derivatives=False):
    """精确分段积分。selected 是互距至少 10 cm 的候选索引。"""
    score = 0.
    if derivatives:
        grad, flip = np.zeros((2, len(law[0][0])))
    for l, r, w in law:
        e, tp, d = _states(l, r, w, selected)
        score += np.dot(np.diff(e), 2*tp/d)
        if derivatives:
            # 对连续松弛求导，用于区间调度。单点增删则用精确有限差分。
            def effect(den):
                return _integrate(e, 2/den, l, r) - _integrate(e, 2*tp/(d*den), l, w)
            grad += effect(d)
            delta = effect(d+1)
            if len(selected):
                a, b = l[selected], r[selected]
                safe = np.maximum(d-1, 1)
                delta[selected] = (_integrate(e, 2*tp/(d*safe), a, w)
                                   - _integrate(e, 2/safe, a, b))
            flip += delta
    if derivatives:
        return score/len(law), grad/len(law), flip/len(law)
    return score/len(law)


def predecessors(z):
    return np.minimum(np.arange(len(z)), np.searchsorted(z, z-.10+1e-10, side='right'))


def schedule(weight, prev):
    """最大权不交窗口。平分时沿用较低处的方案。"""
    val = [0.]
    take = []
    for j, gain in zip(prev, weight):
        alt = val[j]+gain
        take.append(alt > val[-1] + TOL)
        val.append(alt if take[-1] else val[-1])
    out = []
    i = len(weight)
    while i:
        if take[i-1]:
            out.append(i-1)
            i = prev[i-1]
        else:
            i -= 1
    return np.array(out[::-1], dtype=int)


def maximize(z, law, comb_only):
    """长序列近似求解。每次接受均检查完整联合目标。"""
    prev = predecessors(z)
    active = np.mean([np.minimum(1., w-l) for l, r, w in law], axis=0)
    hit = np.mean([np.minimum(1., r-l) for l, r, w in law], axis=0)
    locked = (active <= TOL) & comb_only
    if comb_only:
        assert np.array_equal(prev, np.arange(len(z)))
        chosen = np.arange(len(z))
    else:
        chosen = schedule(hit - .40*active, prev)
        if not chosen.size:
            chosen = np.array([int(np.argmax(hit))])
    history = []
    for _ in range(12):
        score, grad, flip = objective(law, chosen, True)
        history.append(float(score))
        grad[locked] = 1.
        proposal = schedule(grad, prev)
        if proposal.size and objective(law, proposal) > score + TOL:
            chosen = proposal
            continue
        # 只增补不与当前集合冲突的位置。已选位置一律允许删除，保留覆盖。
        banned = np.zeros(len(z)+1, dtype=int)
        np.add.at(banned, prev[chosen], 1)
        np.add.at(banned, np.searchsorted(z, z[chosen]+.10-1e-10), -1)
        valid = np.cumsum(banned[:-1]) == 0
        valid[chosen] = len(chosen) > 1
        flip[locked | ~valid] = -np.inf
        best = int(np.argmax(flip))
        if flip[best] <= TOL:
            break
        candidate = np.setxor1d(chosen, [best])
        if objective(law, candidate) <= score + TOL:
            break
        chosen = candidate
    final = float(objective(law, chosen))
    assert np.all(np.diff(z[chosen]) >= .10-1e-9) and final >= history[0]-TOL
    return chosen, dict(expected=final, initial=history[0], steps=len(history), history=history)


def comb_grid(pair):
    return np.arange(pair[0], 50., pair[1]).round(5)


def decode(z, p, model, *, comb_pair=None, details=False):
    """输入单树米制厘米网格、同长度概率向量、冻结参数。返回升序米制位置。"""
    z = np.asarray(z, dtype=float)
    if isinstance(model, (str, Path)):
        model = json.loads(Path(model).read_text())
    no = model['source'] == 'NO'
    if comb_pair is not None and not no:
        raise ValueError("comb_pair only applies to NO")
    candidates = comb_grid(comb_pair if comb_pair is not None else model['comb']) if no else z
    if not len(candidates) or (no and np.any(np.diff(candidates) < .1-1e-9)):
        raise ValueError("comb must be nonempty with step >= 0.10 m")
    q = calibrated(z, p, model)
    b, rate = intensity(z, q)
    law = list(scenarios(b, rate, model['corr'], model['tops'], candidates))
    chosen, note = maximize(candidates, law, no)
    points = np.round(candidates[chosen], 6).tolist()
    if details:
        return points, note, q
    return points


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('curve', help="NPZ with z and p, no labels")
    args = ap.parse_args()
    with np.load(args.curve, allow_pickle=False) as a:
        print(json.dumps(decode(a['z'], a['p'], args.model)))
