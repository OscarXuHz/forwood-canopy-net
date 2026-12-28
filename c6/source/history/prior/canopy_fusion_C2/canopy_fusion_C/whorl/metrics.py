"""本地评测。按树键匹配，所有高度和直径单位为米。"""
from math import sqrt, fsum, isfinite, floor
from bisect import bisect_left
from statistics import mean

SOURCES = ('FI', 'NO', 'SE')
EPS = 1e-9


def source(tree):
    return 'FI' if tree.isdigit() else 'NO' if tree.startswith('plot') else 'SE'


def f1(ref, pred):
    """按高度从低到高求容差内的最大一对一匹配。"""
    r = sorted(ref)
    assert r and all(map(isfinite, r))
    p = sorted(pred)
    assert all(map(isfinite, p))
    p = [z for z in p if z <= r[-1] + .05 + EPS]
    i = hits = 0
    for z in p:
        while i < len(r) and r[i] < z - .05 - EPS:
            i += 1
        if i < len(r) and r[i] <= z + .05 + EPS:
            hits += 1
            i += 1
    return 2 * hits / (len(r) + len(p))


def whorls(ref, pred, comb):
    report = {}
    for s in SOURCES:
        ids = [k for k in ref if source(k) == s]
        if not ids:
            continue
        a = mean(f1(ref[k], pred.get(k, [])) for k in ids)
        b = mean(f1(ref[k], comb[k]) for k in ids)
        if b == 1:
            raise ValueError('等距基准满分，Skill 无定义')
        report[s] = dict(trees=len(ids), covered=sum(bool(pred.get(k)) for k in ids),
                         F1=a, F1comb=b, Skill=(a-b)/(1-b))
    report['macro'] = mean(d['Skill'] for d in report.values())
    return report


def grid(top):
    return [.6, 1.3, *range(2, floor(top+EPS)+1)]


def interpolate(profile, z):
    i = bisect_left(profile, (z,))
    for j in (i, i-1):
        if 0 <= j < len(profile) and abs(profile[j][0]-z) <= EPS:
            return profile[j][1]
    if i == 0 or i == len(profile):
        return None
    a, b = profile[i-1], profile[i]
    return a[1] + (b[1]-a[1])*(z-a[0])/(b[0]-a[0])


def stems(ref, pred):
    report = {}
    for s in (*SOURCES, 'pooled'):
        ids = [k for k in ref if s == 'pooled' or source(k) == s]
        errors, covered = [], 0
        for k in ids:
            r, p = sorted(ref[k]), sorted(pred.get(k, []))
            for t in (r, p):
                assert len({z for z, d in t}) == len(t)
                assert all(isfinite(z) and isfinite(d) for z, d in t)
            for z in grid(r[-1][0]):
                d = interpolate(r, z)
                if d is None:
                    continue
                dp = interpolate(p, z)
                covered += dp is not None
                errors.append((dp or 0.)-d)
        if errors:
            report[s] = dict(trees=len(ids), predicted=sum(bool(pred.get(k)) for k in ids),
                             heights=len(errors), covered=covered, bias=mean(errors),
                             RMSE=sqrt(fsum(e*e for e in errors)/len(errors)))
    return report
