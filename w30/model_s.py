"""Exterior opposing bark measurements for the NO segment from 4 through 9 m.

One Growth track and one group-calibrated stem fit, distances in metres.

The basal NO output at z <= 3 m uses the crown-scale and reciprocal-taper
operation. All other outputs follow the thin-arc projection. Neither changes
the common geometry or the design used to calibrate the stem.
"""
import numpy as np
from scipy.linalg import solveh_banded

__all__ = ("extract", "fit", "predict")

_STEP = 0.25
_BAND_LIMIT = 24000
_VOX_LIMIT = 1800
_SECTORS = 24


def _slice(data, index, heights, h, half, rng):
    """Bound the memory of each horizontal query, even for dense scans."""
    lo, hi = np.searchsorted(heights, [max(0.035, h - half), h + half])
    if hi - lo > _BAND_LIMIT:
        sel = lo + rng.choice(hi - lo, _BAND_LIMIT, replace=False)
        take = index[sel]
    else:
        take = index[lo:hi]
    return np.asarray(data[take], dtype=np.float64)


def _voxels(p, dh, cell, rng, search):
    """One centroid per footprint cell. Vertical persistence has modest extra weight."""
    a, b = np.floor(p.T / cell).astype(np.int64)
    key = a * (int(b.max() - b.min()) + 1) + b
    order = np.argsort(key)
    start = np.r_[0, 1 + np.flatnonzero(np.diff(key[order]))]
    count = np.diff(np.r_[start, len(order)])
    xy = np.add.reduceat(p[order], start, axis=0) / count[:, None]
    t = dh[order]
    span = np.maximum.reduceat(t, start) - np.minimum.reduceat(t, start)
    w = 1 + 0.28 * np.minimum(np.log(count), 2.5) + np.minimum(span / 0.10, 1.0)
    t = np.add.reduceat(t, start) / count
    if search:
        # In a wide search prefer compact clumps to isolated foliage.
        g = np.floor(xy / 0.14).astype(np.int64)
        key = g[:, 0] * (int(np.ptp(g[:, 1])) + 1) + g[:, 1]
        _, inv, pop = np.unique(key, return_inverse=True, return_counts=True)
        w *= 0.40 + 0.60 * np.minimum(pop[inv] / 14.0, 1.0)
    if len(w) > _VOX_LIMIT:
        prob = w * w
        take = rng.choice(len(w), _VOX_LIMIT, replace=False, p=prob / prob.sum())
        return xy[take], t[take], w[take]
    return xy, t, w


def _triples(xy, w, n, rng):
    """Vectorized circumcircles of small, deterministically sampled triples."""
    ids = rng.choice(len(w), size=(3, n), replace=True, p=w / w.sum())
    a, b, c = xy[ids]
    u, v = (b - a).T
    s, t = (c - a).T
    det = 2 * (u * t - s * v)
    keep = np.abs(det) > 1e-6
    det = det[keep]
    e, f = u * u + v * v, s * s + t * t
    dx = (t * e - v * f)[keep] / det
    dy = (u * f - s * e)[keep] / det
    return np.column_stack((a[keep, 0] + dx, a[keep, 1] + dy, np.hypot(dx, dy)))


def _sectors(vec):
    return np.floor((np.arctan2(vec[:, 1], vec[:, 0]) + np.pi)
                    * (_SECTORS / (2 * np.pi))).astype(int) % _SECTORS


def _candidate(xy, w, r0, roam, rng, max_r):
    """Rank hypotheses with bounded arrays, then check angular support."""
    search = r0 is None
    if search:
        cand = _triples(xy, w ** 2.5, 384, rng)
        keep = (cand[:, 2] >= 0.012) & (cand[:, 2] <= max_r)
        cand = cand[keep]
        if not len(cand):
            return None
        prior = np.ones(len(cand))
    else:
        dist = np.hypot(*xy.T)
        rlim = 0.016 + 0.32 * r0 + 0.18 * roam
        close = max(0.009, 0.10 * r0 + 0.55 * roam)
        prob = w * (0.045 + 1 / (1 + ((dist - r0) / close) ** 2))
        cand = _triples(xy, prob, 84, rng)
        d = np.hypot(*cand[:, :2].T)
        keep = ((d < 2.5 * roam) & (np.abs(cand[:, 2] - r0) < rlim)
                & (cand[:, 2] > 0.005) & (cand[:, 2] < max_r))
        # Include the prediction and a concentric fit for short arcs.
        near = np.abs(dist - r0) < rlim
        rm = np.median(dist[near]) if near.any() else r0
        cand = np.vstack(([0.0, 0.0, r0], [0.0, 0.0, max(rm, 0.005)], cand[keep]))
        d = np.hypot(*cand[:, :2].T)
        prior = 1 / (1 + 0.26 * (d / roam) ** 2
                     + 0.37 * ((cand[:, 2] - r0) / (0.60 * rlim)) ** 2)
    if len(w) > 512:
        sample = rng.choice(len(w), 512, replace=False, p=w / w.sum())
        points, weight = xy[sample], w[sample] ** 0.4
    else:
        points, weight = xy, w
    x, y, r = cand.T
    width = (0.013 + 0.030 * r) if search else (0.006 + 0.040 * r)
    delta = np.sqrt((points[:, 0] - x[:, None]) ** 2
                    + (points[:, 1] - y[:, None]) ** 2) - r[:, None]
    delta /= width[:, None]
    mass = np.maximum(0, 1 - (delta * 0.65) ** 2) @ weight
    hole = (delta < -1.6) @ weight
    score = prior * mass / (1 + 1.8 * hole / (mass + 1.0))
    best = np.argsort(score)[-14:]
    # A twig or a narrow patch can score well on mass alone.
    i, j = np.nonzero(np.abs(delta[best]) < 1.35)
    sectors = _sectors(points[j] - cand[best[i], :2])
    counts = np.bincount(i * _SECTORS + sectors, minlength=_SECTORS * len(best))
    cover = (counts.reshape(-1, _SECTORS) > 0).sum(axis=1)
    rank = score[best] * (0.22 + cover / _SECTORS)
    return cand[best[np.argmax(rank)]].copy()


def _ring(xy, dt, wt, circle, r0, roam, half):
    """Robust geometric fit; angular balancing limits the effect of view density."""
    search = r0 is None
    r_init = circle[2]
    target = circle.copy() if search else np.array([0., 0., r0])
    # A weak centre/radius constraint resolves the near-null mode of a short arc.
    for step in (2.6, 1.8, 1.25, 1.0):
        vec = xy - circle[:2]
        d = np.maximum(np.hypot(*vec.T), 1e-8)
        err = d - circle[2]
        scale = (0.0060 if search else 0.0034) + 0.021 * circle[2]
        robust = 1.0 / (1 + (err / (step * scale)) ** 2)
        use = robust > 0.045
        if use.sum() < 5:
            return None
        sec = _sectors(vec[use])
        weights = wt[use] * robust[use] ** 1.35
        density = np.bincount(sec, weights=weights)
        weights /= np.sqrt(1 + density[sec] / 3)
        a = np.column_stack((vec[use] / d[use, None], np.ones(len(sec))))
        aw = a.T * weights
        reg = min(0.045, (scale / max(roam, 0.01)) ** 2 * 0.28)
        penalty = weights.sum() * (0.0008 if search else max(0.001, reg))
        mat = aw @ a + np.eye(3) * penalty
        shift = np.linalg.solve(mat, aw @ err[use] + penalty * (target - circle))
        circle += shift * min(1.0, (0.007 + 0.14 * r_init) / (np.linalg.norm(shift) + 1e-12))
        if circle[2] < 0.004:
            return None
    vec = xy - circle[:2]
    err = np.hypot(*vec.T) - circle[2]
    scale = (0.008 if search else 0.0045) + 0.026 * circle[2]
    use = np.abs(err) < 2.0 * scale
    n = int(use.sum())
    if n < 6:
        return None
    sec = _sectors(vec[use])
    occ = np.bincount(sec, minlength=_SECTORS) > 0
    arc = float(occ.mean())
    opposite = float((occ & np.roll(occ, _SECTORS // 2)).mean())
    inner = wt[err < -2.0 * scale].sum()
    inside = wt[use].sum()
    outer = wt[(err >= 2.0 * scale) & (err < max(0.04, 0.6 * circle[2]))].sum()
    purity = inside / (inside + 3.5 * inner + 0.55 * outer)
    noise = float(np.median(np.abs(err[use])))
    spread = min(1.0, np.std(dt[use]) / (half * 0.32))
    quality = (min(1.0, n / 26) ** 0.55 * min(1.0, (0.90 * arc + 0.32 * opposite) / 0.81)
               * purity ** 1.1 * (0.66 + 0.34 * spread)
               / (1 + (noise / (1.15 * scale)) ** 3))
    if not search:
        jump = np.hypot(*circle[:2]) / roam
        change = abs(circle[2] - r0) / (0.012 + 0.25 * r0)
        quality /= 1 + 0.12 * jump ** 2 + 0.18 * change ** 2
    return circle, quality, arc, purity, noise, n


def _section(points, h, half, ctr, tilt, r0, roam, rng, max_r):
    """Estimate a circular section in a plane normal to local stem direction."""
    if len(points) < 6:
        return None
    search = r0 is None
    dh = points[:, 2] - h
    off = points[:, :2] - ctr
    if not search:
        off -= dh[:, None] * tilt
        reach = 1.44 * r0 + 2.3 * roam + 0.028
        use = (np.abs(off[:, 0]) < reach) & (np.abs(off[:, 1]) < reach)
        if use.sum() < 6:
            return None
        off, dh = off[use], dh[use]
    # Remove horizontal stretching of oblique cross sections. Invert for centre.
    length = np.sqrt(1 + tilt @ tilt)
    off -= ((off @ tilt) / (length * (length + 1)))[:, None] * tilt
    cell = 0.009 if search else np.clip(0.024 * r0, 0.003, 0.007)
    xy, dt, wt = _voxels(off, dh, cell, rng, search)
    if len(xy) < 6:
        return None
    cand = _candidate(xy, wt, r0, roam, rng, max_r)
    if cand is None:
        return None
    obs = _ring(xy, dt, wt, cand, r0, roam, half)
    if obs is None:
        return None
    circle, quality, arc, purity, noise, n = obs
    radius = circle[2]
    dc = circle[:2] + tilt * ((tilt @ circle[:2]) / (length + 1))
    if radius > max_r or (search and radius < 0.012):
        return None
    if not search and (np.linalg.norm(dc) > 2.7 * roam
                       or abs(radius - r0) > 0.023 + 0.42 * r0 + 0.22 * roam):
        return None
    return np.array([*(ctr + dc), radius, quality, arc, purity, noise, n])


def _shape(z, height):
    """A weak reference taper, normalized at breast height (or below on short stems)."""
    ref = min(1.30, height * 0.32)
    t = np.maximum(height - z, 0.0) / max(height - ref, 0.05)
    foot = np.maximum(0.0, ref - np.maximum(z, 0.25))
    return t ** 0.64 * (1 + 0.062 * foot ** 1.65)


def _wmedian(value, weight):
    order = np.argsort(value)
    c = np.cumsum(weight[order])
    return float(value[order[np.searchsorted(c, 0.5 * c[-1])]])


def _locate(data, order, heights, hs, height, rng, max_r):
    """Find the low stem by agreement of independently detected rings."""
    default = np.clip(height / 155.0, 0.013, 0.38)
    origin = np.median(data[order[::max(1, len(order) // 4096)], :2], axis=0).astype(float)
    rings, ids = [], []
    seen = set()
    for h in (1.25, 0.75, 1.75, 2.5, 3.25, 4.0, 0.5, 0.24 * height, 0.37 * height):
        i = int(np.argmin(np.abs(hs - h)))
        if i in seen or hs[i] > 0.8 * height:
            continue
        seen.add(i)
        p = _slice(data, order, heights, hs[i], 0.115, rng)
        s = _section(p, hs[i], 0.115, origin, np.zeros(2), None, 0.12, rng, max_r)
        if s is None or s[3] < 0.095:
            continue
        rings.append(s)
        ids.append(i)
        if len(rings) >= 5 and np.sum(np.array(rings)[:, 3] > 0.58) >= 4:
            break
    if not rings:
        i = int(np.argmin(np.abs(hs - min(1.25, 0.35 * height))))
        p = _slice(data, order, heights, hs[i], 0.52, rng)
        if len(p):
            origin = np.median(p[:, :2], axis=0)
        return i, origin, np.zeros(2), default * _shape(hs[i], height), 0.0
    a = np.array(rings)
    u = hs[ids]
    r = a[:, 2] / _shape(u, height)
    q = a[:, 3] ** 1.55 * np.minimum(1, np.sqrt(a[:, 7] / 40))
    q /= 1 + (np.log(r / default) / 1.0) ** 4
    dh = np.abs(u[:, None] - u)
    dr = np.abs(r[:, None] - r)
    dc = np.linalg.norm(a[:, None, :2] - a[None, :, :2], axis=2)
    support = 1 / (1 + (dc / (0.045 + 0.20 * dh)) ** 3
                   + (dr / (0.015 + 0.12 * r)) ** 3)
    k = int(np.argmax(q ** 0.5 * (support @ q) / (1 + 0.08 * np.abs(u - 1.3))))
    du = u - u[k]
    w = q * support[k] / (1 + (du / 1.8) ** 4)
    slope = ((w * du) @ (a[:, :2] - a[k, :2])) / (0.002 + w @ (du * du))
    slope *= min(1, 0.55 / (1e-8 + np.linalg.norm(slope)))
    return ids[k], a[k, :2], slope, a[k, 2], float(a[k, 3])


def _track(data, order, heights, hs, height, rng, max_r):
    start, base, slope, radius, init_q = _locate(
        data, order, heights, hs, height, rng, max_r)
    form = np.maximum(_shape(hs, height), 0.025)
    rbase = radius / form[start]
    obs = np.zeros((len(hs), 8))
    # Sweep from the same anchor in both directions. Do not learn from missing rings.
    for direction in (1, -1):
        center, vel, r = base.copy(), slope.copy(), radius
        last_h = hs[start]
        gap = 0.0 if init_q > 0.2 else 0.7
        for i in range(start, len(hs) if direction > 0 else -1, direction):
            h = hs[i]
            step = h - last_h
            last_h = h
            if step:
                center = center + step * vel
                shrink = min(0.16, 0.016 + gap * 0.03)
                r = ((1 - shrink) * r / form[i - direction] + shrink * rbase) * form[i]
            r = np.clip(r, 0.006, max_r)
            roam = min(0.26, 0.037 + 0.095 * r + 0.11 * gap)
            half = min(0.225, 0.14 + 0.026 * gap)
            p = _slice(data, order, heights, h, half, rng)
            s = _section(p, h, half, center, vel, r, roam, rng, max_r)
            obs[i, :2], obs[i, 2] = center, r
            if s is not None:
                # Reject persistent jumps to a neighbouring limb after occlusion.
                delta = abs(s[2] - rbase * form[i])
                tol = 0.016 + rbase * (0.17 + 0.25 * form[i])
                s[3] /= 1 + (delta / tol) ** 4
                obs[i] = s
            if s is None or s[3] < 0.115:
                gap += _STEP
                vel *= 0.96
                continue
            gain = min(1., 1.48 * s[3])
            error = s[:2] - center
            if step:
                vel += gain * 0.31 * error / (step + direction * gap)
                vel *= min(1., 0.65 / (np.linalg.norm(vel) + 1e-10))
            center = center + (0.24 + 0.72 * gain) * error
            r += 0.74 * gain * (s[2] - r)
            if h < 0.38 * height and h > 0.45:
                rbase += 0.16 * gain * (r / form[i] - rbase)
            gap = min(1.0, gap + _STEP) * (1 - gain)
    return obs


def _smooth(v, weight, target, anchor, bend, tension):
    """Banded least squares with first and second differences, linear memory."""
    n = len(weight)
    reg = np.broadcast_to(anchor, (n,))
    rhs = weight * v + reg * target
    if n < 3:
        return rhs / (weight + reg)
    band = np.zeros((3, n))
    band[0] = weight + reg
    band[0, :-1] += tension
    band[0, 1:] += tension
    band[1, :-1] -= tension
    band[0, :-2] += bend
    band[0, 1:-1] += 4 * bend
    band[0, 2:] += bend
    band[1, :-2] -= 2 * bend
    band[1, 1:-1] -= 2 * bend
    band[2, :-2] += bend
    return solveh_banded(band, rhs, lower=True, check_finite=False)


def _axis(hs, obs):
    pos = obs[:, :2] - obs[0, :2]
    w = obs[:, 3] ** 2
    fit = np.column_stack([_smooth(v, w, v, 0.004, 2.4, 0.004) for v in pos.T])
    dist = np.linalg.norm(fit - pos, axis=1)
    w = w / (1 + (dist / 0.026) ** 2)
    fit = np.column_stack([_smooth(v, w, v, 0.002, 1.6, 0.002) for v in pos.T])
    slope = np.gradient(fit, hs, axis=0) if len(hs) > 1 else np.zeros_like(fit)
    return fit + obs[0, :2], slope, np.linalg.norm(fit - pos, axis=1)


def _reference(hs, height, diameter, q):
    form = np.maximum(0.06, _shape(hs, height))
    expect = np.clip(height / 77.5, 0.026, 0.76)
    ref = min(1.30, height * 0.32)
    w = q ** 2.3 / (1 + ((hs - ref) / min(1.5, ref)) ** 2)
    w *= (hs >= min(0.48, 0.18 * height)) & (hs < 0.62 * height)
    if w.sum() < 1e-6:
        return expect, 0.
    dbh = diameter / form
    med = _wmedian(dbh, w)
    w /= 1 + ((dbh - med) / (0.012 + 0.065 * med)) ** 2
    level = (w @ dbh) / w.sum()
    reliability = min(1., (w.sum() / 1.45) ** 0.55)
    # Weak evidence for an implausible scale should not set the full-tree diameter.
    mix = min(1., 2.1 * reliability)
    mix /= 1 + (1 - reliability) * (np.log(max(level, 0.001) / expect) / 1.15) ** 4
    return mix * level + (1 - mix) * expect, reliability


def _tube(data, order, heights, hs, height, obs, dbh, rng):
    """Pool lower-stem points across heights if separate arcs constrain scale poorly."""
    top = min(2.65, height * 0.35)
    if top < 1.5:
        return dbh, 0.
    h0 = (top + 0.48) / 2
    half = top - h0
    p = _slice(data, order, heights, h0, half, rng)
    if len(p) < 26:
        return dbh, 0.
    low = (hs >= 0.45) & (hs <= top)
    a = np.column_stack((np.ones(low.sum()), hs[low] - h0))
    xy = obs[low, :2]
    pos = xy - xy[0]
    weights = 0.08 + np.minimum(obs[low, 3], 0.32)
    for step in range(3):
        aw = a.T * weights
        line = np.linalg.solve(aw @ a + np.diag([0., 0.012]), aw @ pos)
        weights /= 1 + np.sum((a @ line - pos) ** 2, axis=1) / 0.082 ** 2
    anchor = xy[0] + line[0]
    slope = line[1]
    t = p[:, 2] - h0
    xy = p[:, :2] - anchor
    roi = np.linalg.norm(xy - t[:, None] * slope, axis=1) < 0.12 + 0.85 * dbh
    if roi.sum() < 25:
        return dbh, 0.
    ids = np.flatnonzero(roi)
    if len(ids) > 3200:
        ids = rng.choice(ids, 3200, replace=False)
    t, xy = t[ids], xy[ids]
    shape = _shape(h0 + t, height)
    r0 = dbh * 0.5
    rel = xy - t[:, None] * slope
    rm = np.median(np.hypot(*rel.T) / shape)
    starts = [np.r_[0., 0., slope, r0], np.r_[0., 0., slope, rm]]
    circle = _candidate(rel / shape[:, None], np.ones(len(t)), None, 0.15,
                        rng, min(0.82, 2.15 * r0))
    if circle is not None:
        starts.append(np.r_[circle[:2], slope, circle[2]])
    best, quality = dbh, 0.
    zone = np.clip(((t / half + 1) * 4).astype(int), 0, 7)
    freq = np.bincount(zone)
    wz = 1 / np.maximum(freq[zone], max(4., len(t) / 12.))
    for par in starts:
        # Jointly optimize two position and two lean components and a single scale.
        for width in (0.043, 0.031, 0.023, 0.016, 0.012, 0.010, 0.009, 0.009):
            v = par[2:4]
            vec = xy - par[:2] - t[:, None] * v
            proj = vec - ((vec @ v) / (1 + v @ v))[:, None] * v
            dist = np.sqrt(np.maximum(1e-14, (vec * proj).sum(axis=1)))
            unit = proj / dist[:, None]
            err = dist - par[4] * shape
            weight = wz / (1 + (err / width) ** 2) ** 1.5
            jac = np.column_stack((unit, unit * t[:, None], shape))
            aw = jac.T * weight
            delta = np.linalg.solve(aw @ jac + np.eye(5) * 0.001, aw @ err)
            par += delta * min(1., 0.075 / (1e-9 + np.linalg.norm(delta)))
        if not (0.45 * r0 < par[4] < 1.85 * r0) or np.linalg.norm(v) > 0.55:
            continue
        good = np.abs(err) < 0.012 + 0.016 * par[4]
        if good.sum() < 23:
            continue
        strata = np.count_nonzero(np.bincount(zone[good]) >= 2)
        if strata < 6:
            continue
        angle = np.unique(_sectors(unit[good])).size
        support = np.sum(wz[good]) / np.sum(wz)
        ratio = 2 * par[4] / (height / 77.5)
        strength = (min(1., good.sum() / 58.) * strata / 8 * min(1., angle / 10.)
                    * support ** 1.6 / (1 + (np.log(ratio) / 0.82) ** 4))
        if strength > quality:
            best, quality = 2 * par[4], strength
    return best, quality


def _profile(data, order, heights, hs, height, obs, drift, rng):
    """Robust continuous taper through supported observations, free to depart from prior."""
    d = 2 * obs[:, 2]
    q = obs[:, 3] / (1 + (drift / (0.021 + d * 0.045)) ** 2)
    q *= np.clip((hs - 0.22) / 0.25, 0, 1)
    dbh, confidence = _reference(hs, height, d, q)
    if confidence < 0.75:
        diameter, strength = _tube(data, order, heights, hs, height, obs, dbh, rng)
        gain = np.clip((strength - 0.12) / 0.42, 0, 1) * (1 - confidence / 0.75)
        dbh += gain * (diameter - dbh)
        confidence = max(confidence, min(0.80, strength))
    template = dbh * _shape(hs, height)
    q /= 1 + (np.abs(d - template) / (0.025 + dbh * 0.19 + 0.18 * template)) ** 4
    tail = np.maximum(0.08, 1 - hs / height) ** 0.43
    res = (d - template) / tail
    anchor = 0.003 + (hs > height - 0.33) * 0.12
    robust = np.ones(len(hs))
    for iteration in range(3):
        w = q ** 2.35 * robust
        trend = _smooth(res, w, 0., anchor, 6.0, 0.40)
        error = d - (template + trend * tail)
        robust = 1 / (1 + (error / (0.009 + 0.028 * template)) ** 2)
    confidence_local = _smooth(q * np.sqrt(robust), np.ones(len(q)), 0., 0.001, 0., 1.4)
    return dbh, confidence, trend, np.clip(confidence_local, 0, 1)


def _observe(data, order, heights, h, center, slope, coarse, near, rng, max_r):
    """A narrow independent measurement at the requested height, widened when sparse."""
    r = max(0.0055, coarse * 0.5)
    roam = 0.018 + 0.060 * r + 0.046 * (1 - near) ** 2
    best = None
    for half in (0.086, 0.205):
        p = _slice(data, order, heights, h, half, rng)
        s = _section(p, h, half, center, slope, r, roam, rng, max_r)
        if s is None:
            continue
        s[3] /= 1 + ((2 * s[2] - coarse) / (0.015 + 0.10 * coarse)) ** 2
        if half > 0.1:
            s[3] *= 0.88
        if best is None or s[3] > best[3]:
            best = s
        if best[3] >= 0.63:
            break
    if best is None:
        return np.array([coarse, 0., 0., 0., 0., 0.])
    return np.array([2 * best[2], *best[3:7], np.log1p(best[7])])


# Columns 0..19 are the shared Growth state. Keep the routing decision
# in input precision and reserve the final three columns for FI / NO / SE.
_LIVE, _Z, _H, _U, _DBH, _BASE_Q, _REF, _SMOOTH, _LOCAL, _Q, _NEAR, _ARC, \
    _PURITY, _NOISE, _LOGN, _TILT, _MID, _UPPER, _LAST, _GEO = range(20)
_UNSUPPORTED, _CROWN, _NO_LOW = 20, 21, 22
_WIDTH = 26


def extract(xyz, source, z):
    """Return one fixed-width float32 feature row per requested height."""
    data = np.asarray(xyz)
    z = np.asarray(z, dtype=np.float64).reshape(-1)
    X = np.zeros((len(z), _WIDTH), dtype=np.float64)
    X[:, _Z] = z
    X[:, _NO_LOW] = (source == "NO") & (z <= 3.0)
    X[:, -3:] = [source == name for name in ("FI", "NO", "SE")]
    if len(data) == 0 or not len(z):
        return _with_external_shift(X)
    height = float(np.max(data[:, 2]))
    X[:, _H] = height
    live = z < height
    X[:, _LIVE] = live
    if height <= 0 or not live.any():
        return _with_external_shift(X)
    X[:, _U] = np.clip(z / height, 0, 1)
    rng = np.random.default_rng(7163)
    order = np.argsort(data[:, 2], kind="stable")
    heights = np.asarray(data[order, 2], dtype=np.float64)
    if source == "NO" and height > 4.0:
        # A robust transverse extent measured from this tree alone. A separate
        # subsample leaves the original stem search and its RNG stream intact.
        lo, hi = np.searchsorted(heights, [height * 0.15, height * 0.92])
        if hi - lo >= 64:
            stride = max(1, (hi - lo + 65535) // 65536)
            xy = np.asarray(data[order[lo:hi:stride], :2], dtype=np.float64)
            delta = xy - np.median(xy, axis=0)
            radius = np.quantile(np.hypot(delta[:, 0], delta[:, 1]), 0.80)
            if radius > 0.1:
                X[:, _CROWN] = radius
    hs = np.arange(_STEP, height, _STEP)
    if not len(hs):
        hs = np.array([0.50 * height])
    max_r = min(1.0, 0.14 + 0.027 * height)
    obs = _track(data, order, heights, hs, height, rng, max_r)
    axis, tangent, drift = _axis(hs, obs)
    dbh, conf, trend, near = _profile(data, order, heights, hs, height, obs, drift, rng)
    X[:, _DBH] = dbh
    X[:, _BASE_Q] = conf
    X[:, _REF] = dbh * _shape(z, height)
    tail = np.maximum(1 - z / height, 0.) ** 0.43
    X[:, _SMOOTH] = np.maximum(0, X[:, _REF] + np.interp(z, hs, trend) * tail)
    X[:, _NEAR] = np.interp(z, hs, near)
    X[:, _TILT] = np.interp(z, hs, np.linalg.norm(tangent, axis=1))
    for frac, col in ((0.32, _MID), (0.57, _UPPER)):
        h = frac * height
        val = np.interp(h, hs, trend) / max(dbh, 0.04)
        X[:, col] = val * min(1., 2.5 * np.interp(h, hs, near))
    supported = hs[near >= 0.32]
    X[:, _LAST] = supported[-1] / height if len(supported) else 0.
    centers = np.column_stack([np.interp(z, hs, x) for x in axis.T])
    slopes = np.column_stack([np.interp(z, hs, x) for x in tangent.T])
    for i in np.flatnonzero(live):
        X[i, [_LOCAL, _Q, _ARC, _PURITY, _NOISE, _LOGN]] = _observe(
            data, order, heights, z[i], centers[i], slopes[i],
            X[i, _SMOOTH], X[i, _NEAR], rng, max_r)
    # Leave clear local evidence intact and shrink inconsistent sections.
    direct = 0.78 * X[:, _Q] ** 1.35 * (0.58 + 0.42 * X[:, _NEAR])
    X[:, _GEO] = X[:, _SMOOTH] + direct * (X[:, _LOCAL] - X[:, _SMOOTH])
    X[~live, _GEO] = 0.
    # No change to the search, state, profile, local confidence, or RNG.
    # Never let observations from the support check enter the calibration.
    for i in np.flatnonzero(live & (z >= .50 * height)):
        X[i, _UNSUPPORTED] = _unsupported(
            data, order, heights, hs, axis, tangent, z[i], height,
            X[i, _GEO], X[i, _REF], X[i, _BASE_Q])
    active = X[:, _UNSUPPORTED] > 0.
    if active.any():
        limit = _longitudinal_excess(hs, trend, height, z[active])
        X[active, _UNSUPPORTED] = np.minimum(X[active, _UNSUPPORTED], limit)
    # Read-only exterior evidence after the last original geometry operation.
    # Test the target boundaries before casting z to float32.
    target = (source == "NO") & live & (z >= 4.) & (z <= 9.)
    if not np.any(target):
        return _with_external_shift(X)
    args = (data, order, heights, hs, axis, tangent, height, dbh, trend)
    low = _opposed_zone(*args, 1.15, 6)
    high = _opposed_zone(*args, 9.15, 10)
    delta = _opposed_scale(low, high)
    return _with_external_shift(X, np.where(target, delta, 0.))


def _longitudinal_excess(hs, trend, height, h):
    """Cap a local inward correction by newly accumulated taper excess.

    Reflect the tip about h to get a lower station one remaining stem
    length away. Do not extrapolate through the basal flare. Both residuals
    are evaluated from the same uncorrected, smoothed 25 cm geometry.
    An excess already present below is part of this tree's own form.
    """
    lower = np.maximum(min(1.30, .32*height), h-(height-h))
    def departure(at):
        tail = np.maximum(1.-at/height, 0.)**.43
        return np.maximum(0., np.interp(at, hs, trend)*tail)
    return np.maximum(0., departure(h)-departure(lower))


def _design(X):
    """Low-rank corrections in metres. Scale each column by its prior effect size."""
    x = np.asarray(X, dtype=np.float64)
    u, dbh, baseq, ref, smooth, local, q, near, arc, purity, noise, logn, tilt, mid, upper, last, geo = \
        x[:, _U:_GEO + 1].T
    h = x[:, _H]
    end = np.minimum(1., np.maximum(0., h - x[:, _Z]) / 1.5) ** 0.65
    quality = np.clip(0.40 * q + 0.60 * near, 0, 1)
    weak = 1 - quality
    miss = 1 - baseq
    a = np.clip((h - 19.) / 12., -1.8, 1.8)
    stout = np.clip((dbh - h / 78.) / (0.06 + h / 240.), -1.7, 1.7)
    above = np.clip((u - last) * 3., 0., 1.)
    flare = np.clip((1.3 - x[:, _Z]) / 0.7, 0., 1.)
    t = 2 * u - 1
    # Allow a larger shape correction where local geometry is unreliable.
    f = (ref + 0.048 * end) * (0.013 + 0.080 * weak)
    b = 0.004 * end
    scale = (0.17 * ref + 0.012 * end) * miss
    common = [
        b, 0.022 * geo, b * t, b * stout, b * a * 0.6,
        0.038 * ref * flare, 0.020 * ref * np.minimum(1., tilt / 0.20),
        b * q * np.clip((logn - 4.3) / 1.6, -2., 2.),
        b * q * np.clip((noise - 0.002) / 0.003, -1., 2.),
        b * (purity - arc), 0.45 * (local - smooth) * np.sqrt(q),
        0.30 * (smooth - ref) * (0.18 + weak),
        f, f * t, f * (1.5 * t * t - 0.5), f * above,
        f * np.sin(np.pi * 2 * u) * 0.60,
        f * stout * 0.80, f * a * 0.60, f * t * stout * 0.5,
        f * np.clip(mid * 10., -1.5, 1.5),
        f * np.clip(upper * 9., -1.5, 1.5),
        scale, scale * a, scale * stout, scale * t * 0.55,
    ]
    for country in x[:, -3:].T:
        common.extend((country * b * 0.8, country * f * 0.63,
                       country * f * t * 0.56, country * scale * 0.65))
    return np.column_stack(common), quality


def _wall_support(angle, residual, level, tau):
    """Evidence for this radius, balanced across strata and opposing arcs.

    Return strength saturates once per cell. An outer radial streak should
    not count as many independent votes for a large trunk.
    """
    sectors, bands = 16, 5
    cells = sectors*bands
    hit = np.maximum(0., 1.-(residual/(2.*tau))**2)
    # An interior competing wall or radial continuation into a limb
    # discredits that sector only. Count occupied shells, not raw points.
    inside = residual < -1.65*tau
    outside = residual > 1.65*tau
    shell = np.clip(((residual-1.65*tau)/.024).astype(int), 0, 3)
    support = 0.
    competing = 0.
    alternative = residual < -1.30*tau
    for phase in (0., .5):
        sector = np.floor(angle*sectors/(2*np.pi)+phase).astype(int) % sectors
        cell = level*sectors + sector
        wall = np.zeros(cells)
        np.maximum.at(wall, cell, hit)
        # A missing opposite wall alone is not a smaller-diameter witness.
        # Require an interior arc to recur at the next height, allowing one
        # angular cell for lateral motion. Saturate after four links.
        alt = np.bincount(cell[alternative], minlength=cells).reshape(bands, sectors) > 0
        above = alt[1:] | np.roll(alt[1:], 1, axis=1) | np.roll(alt[1:], -1, axis=1)
        links = np.count_nonzero(alt[:-1] & above)
        competing += .5*min(1., links/4.)
        inner = np.bincount(cell[inside], minlength=cells) > 0
        footprint = np.bincount(4*cell[outside]+shell[outside], minlength=4*cells)
        radial = np.count_nonzero(footprint.reshape(cells, 4), axis=1)
        wall /= 1.+.65*inner+.21*radial
        w = wall.reshape(bands, sectors)
        # Accept small angular displacements from a local bend. Require
        # opposing wall evidence within the same stratum for a full vote.
        far = np.roll(w, sectors//2, axis=1)
        far = np.maximum(far, .65*np.maximum(np.roll(far, 1, axis=1),
                                             np.roll(far, -1, axis=1)))
        pair = np.sqrt(w*far)
        persistence = np.mean(w, axis=0)
        support += .5*(.70*np.mean(pair)+.30*np.mean(persistence**1.5))
    return min(1., support/.52), competing


def _unsupported(data, order, heights, hs, axis, tangent, h, H, d, ref, base_q):
    """Recheck a positive upper-stem departure against normal-plane returns."""
    # Preserve small departures within approximately one radial fit tolerance.
    tolerance = .0045+.013*d
    excess = d-ref-tolerance
    if excess <= 0. or ref <= .018 or base_q <= 0.:
        return 0.
    half = .55
    lo, hi = np.searchsorted(heights, [h-half, h+half])
    if hi-lo < 8:
        return 0.
    ids = order[lo:hi]
    if len(ids) > _BAND_LIMIT:
        # Deterministic height-stratified cap, independent of the tracking RNG.
        ids = ids[np.linspace(0, len(ids)-1, _BAND_LIMIT, dtype=np.int64)]
    p = np.asarray(data[ids], dtype=np.float64)
    t = p[:, 2]
    centre = np.column_stack([np.interp(t, hs, v) for v in axis.T])
    lean = np.column_stack([np.interp(t, hs, v) for v in tangent.T])
    diff = p[:, :2]-centre
    length = np.sqrt(1.+np.sum(lean*lean, axis=1))
    diff -= lean*(np.sum(lean*diff, axis=1)/(length*(1.+length)))[:, None]
    rho = np.hypot(diff[:, 0], diff[:, 1])
    # Translate the candidate wall by only the within-window taper.
    offset = .5*ref*(_shape(t, H)/max(_shape(h, H), .01)-1.)
    err = rho-(.5*d+np.clip(offset, -.015, .015))
    band = (err > -min(.060, .24*d)) & (err < .105)
    if np.count_nonzero(band) < 8:
        return 0.
    level = np.clip(((t[band]-h+half)*(2.5/half)).astype(int), 0, 4)
    spread = np.count_nonzero(np.bincount(level, minlength=5) >= 2)
    if spread < 2:
        return 0.
    azimuth = np.arctan2(diff[band, 1], diff[band, 0])
    evidence, competing = _wall_support(azimuth, err[band], level, tolerance)
    # With little evidence even for a base diameter, do not force the estimate
    # back to a height-only curve. Preserve a part of the excess in all cases.
    reliability = min(1., base_q/.60)*min(1., spread/4.)
    return .80*reliability*competing*(1.-evidence)*min(excess, .05)


def _basal_basis(height, radius):
    return np.array([1., np.log(height / 27.), np.log(radius / 1.5)])


def _fit_basal(rows):
    """A single log scale per stem, with equal mass for each training plot.

    Treat H * sqrt(crown radius) as a weak allometric prior. Use only
    out-of-plot residuals to assess the reliability of this scale.
    """
    examples = []
    counts = {}
    for X, y, group in rows:
        x = np.asarray(X)
        if len(x) == 0 or x[0, -2] < .5 or x[0, _CROWN] <= .1:
            continue
        h, r = float(x[0, _H]), float(x[0, _CROWN])
        z = x[:, _Z].astype(np.float64)
        d = np.asarray(y, dtype=np.float64).reshape(-1)
        use = (x[:, _LIVE] > 0) & (z <= 3.) & np.isfinite(d) & (d > 0)
        if not use.any():
            continue
        target = np.log(d[use] / (.27 * _shape(z[use], h)))
        examples.append((group, _basal_basis(h, r), float(target.mean()), len(target)))
        counts[group] = counts.get(group, 0) + len(target)
    if len(counts) < 3 or len(examples) < 6:
        return np.zeros(4)
    A = np.array([a for _, a, _, _ in examples])
    y = np.array([t for _, _, t, _ in examples])
    w = np.array([n / counts[g] for g, _, _, n in examples])
    prior = np.array([0., 1., .5])
    reg = np.diag([.12, .035, .045])

    def solve(weights):
        aw = A.T * weights
        return np.linalg.solve(aw @ A + reg, aw @ y + reg @ prior)

    errors = np.zeros_like(y)
    for group in counts:
        held = np.array([g == group for g, _, _, _ in examples])
        beta = solve(w * (~held))
        errors[held] = (A[held] @ beta) - y[held]
    log_mse = (w @ (errors ** 2)) / w.sum()
    reliability = 1. / (1. + log_mse / .23 ** 2)
    return np.r_[solve(w), reliability]


def _learn_basal_taper(rows):
    """Learn d(1/diameter)/dz from within-stem contrasts, one vote per plot.

    Differencing within the same tree removes its unknown absolute scale.
    This is a direct fit to measured training diameters. It requires neither
    fitted predictions nor features or labels from a held-out group.
    """
    by_group = {}
    for X, y, group in rows:
        x = np.asarray(X)
        if len(x) == 0 or x[0, -2] < .5:
            continue
        z = x[:, _Z].astype(np.float64)
        d = np.asarray(y, dtype=np.float64).reshape(-1)
        use = ((x[:, _LIVE] > 0) & (z >= float(np.float32(1.3))) & (z <= 3.)
               & np.isfinite(d) & (d > 0.))
        if np.count_nonzero(use) < 2:
            continue
        u = z[use] - z[use].mean()
        v = 1. / d[use]
        if u @ u > 0:
            slope = float((u @ (v - v.mean())) / (u @ u))
            by_group.setdefault(group, []).append(slope)
    if len(by_group) < 3:
        return 0.
    # Constrain the pooled mean slope so diameter cannot increase with height.
    return max(0., float(np.mean([np.mean(vals) for vals in by_group.values()])))


def _basal_profile(d, x, slope):
    """Only the NO basal segment changes. Retain its narrowest estimated scale."""
    if not len(d) or slope <= 0. or x[0, -2] < .5 or x[0, _H] <= 4.:
        return d
    z = x[:, _Z].astype(np.float64)
    low = (x[:, _LIVE] > 0) & (z <= 3.)
    ids = np.flatnonzero(low & (z >= float(np.float32(1.3))))
    if len(ids) < 2 or np.min(d[ids]) <= 0.:
        return d
    # A branch or a swollen butt can enlarge a section. Anchor at the
    # smallest pre-projection estimate; in a tie prefer the higher section.
    anchor = ids[np.lexsort((-z[ids], d[ids]))[0]]
    denom = 1. + slope * d[anchor] * (z[low] - z[anchor])
    if np.all(denom > 0.) and np.isfinite(denom).all():
        d[low] = d[anchor] / denom
    return d


def _adjust_scale(out, x, low):
    """Apply the NO scale to the already projected common estimate."""
    if not len(x) or x[0, -2] < .5 or low[3] <= 0. or x[0, _CROWN] <= .1:
        return out
    mask = (x[:, _LIVE] > 0) & (x[:, _Z] <= 3.)
    if not mask.any():
        return out
    h, r = x[0, _H], x[0, _CROWN]
    z = x[mask, _Z]
    old = np.median(out[mask] / np.maximum(.10, _shape(z, h)))
    if old <= .01:
        return out
    target = .27 * np.exp(np.clip(_basal_basis(h, r) @ low[:3], -2.5, 1.4))
    # One scale error, not separate corrections inferred from individual layers.
    confidence = max(x[0, _BASE_Q], np.mean(np.maximum(x[mask, _Q], x[mask, _NEAR])))
    gain = low[3] * (1. - np.clip(confidence, 0., 1.)) ** 2
    # Feather the scale into the first unchanged integer height.
    t = np.clip((4. - z) / 2.7, 0., 1.)
    out[mask] *= 1. + gain * np.clip(target / old - 1., -.4, .5) * t * t * (3. - 2. * t)
    return out


def _calibration(A, err, ref, weight, train=None):
    """One full coefficient vector. In the leave-plot-out pass only, preserve
    both reduction orders (row removal and zero weighting) in the same solve.
    They can differ by a few ulps. No held label contributes to either system.
    """
    ridge = np.eye(A.shape[1]) * .016**2
    if train is None:
        views = ((A, err, ref, weight),)
    else:
        views = ((A[train], err[train], ref[train], weight[train]),
                 (A, err, ref, weight * train))
    work = [v[3] for v in views]
    for step in range(3):
        grams, rhs = [], []
        for (a, e, _, _), w in zip(views, work):
            normal = a.T * w
            grams.append(normal @ a + ridge)
            rhs.append(normal @ e)
        if train is None:
            solutions = (np.linalg.solve(grams[0], rhs[0]),)
        else:
            solutions = np.linalg.solve(np.stack(grams), np.stack(rhs)[..., None])[..., 0]
        if step < 2:
            for j, (a, e, r, w) in enumerate(views):
                work[j] = w * np.minimum(1., (.034+.060*r)/(np.abs(e-a @ solutions[j])+1.e-10))
    return solutions


def _tables(u, quality, weights):
    """Same coverage kernels, accumulated in the two original arithmetic orders."""
    a = np.maximum(0., 1.-abs(u[:, None]-.05*np.arange(21))/.15)
    b = np.maximum(0., 1.-abs(quality[:, None]-.20*np.arange(6))/.55)
    matrix = (a.T*weights) @ b
    scalar = np.empty_like(matrix)
    for j in range(6):
        for i in range(21):
            scalar[i, j] = weights @ (a[:, i]*b[:, j])
    return matrix, scalar


def _fit_common(rows):
    """One pooled design, equal total mass per anonymous training plot."""
    features, targets, tags = [], [], []
    for X, y, group in rows:
        x = np.asarray(X, dtype=np.float64)
        target = np.asarray(y, dtype=np.float64).reshape(-1)
        keep = (x[:, _LIVE] > 0.) & np.isfinite(target)
        if np.any(keep):
            features.append(x[keep])
            targets.append(target[keep])
            tags.append(group)
    if not features:
        p = _design(np.zeros((1, _WIDTH)))[0].shape[1]
        return np.zeros(p), np.zeros(2), (np.zeros((21, 6)), np.zeros((21, 6)))
    x = np.concatenate(features)
    A, q = _design(x)
    err = np.concatenate(targets)-x[:, _GEO]
    ref = x[:, _REF]
    ids = np.unique(np.asarray(tags), return_inverse=True)[1].reshape(-1)
    membership = np.repeat(ids, [len(y) for y in targets])
    counts = np.bincount(membership)
    weights = (len(tags)/len(counts))/counts[membership]
    gain = np.full(2, .55)
    if len(counts) >= 3:
        validation = np.empty((2, len(err)))
        for k in range(len(counts)):
            held = membership == k
            estimates = _calibration(A, err, ref, weights, ~held)
            for i, coef in enumerate(estimates):
                validation[i, held] = A[held] @ coef
        prior = weights.sum()*.0025**2
        for i, cross in enumerate(validation):
            gain[i] = np.clip(((weights*cross) @ err+.35*prior) /
                              ((weights*cross) @ cross+prior), .08, 1.)
    beta, = _calibration(A, err, ref, weights)
    return beta, gain, _tables(x[:, _U], q, weights)


def _base_fit(rows, seed):
    """Fit from the supplied plots only. The API seed does not alter the result."""
    rows = list(rows)
    common = _fit_common(rows)
    return common, _fit_basal(rows), _learn_basal_taper(rows)


def _confidence(table, u, q, basal):
    a, b = np.clip(20.*u, 0., 20.), np.clip(5.*q, 0., 5.)
    i, j = np.minimum(a.astype(int), 19), np.minimum(b.astype(int), 4)
    t, v = a-i, b-j
    if basal:
        s = (1+i-a) * ((1+j-b)*table[i, j]+v*table[i, j+1])
        s += t * ((1+j-b)*table[i+1, j]+v*table[i+1, j+1])
    else:
        left = table[i, j]*(1.-v)+table[i, j+1]*v
        right = table[i+1, j]*(1.-v)+table[i+1, j+1]*v
        s = (1.-t)*left+t*right
    return np.minimum(1., np.sqrt(s/.85))


def _project(d, q, basal=False):
    """Decreasing weighted block pooling. Keep the original rounding per path."""
    blocks = []
    weights = .08+q**2 if basal else None
    for i, value in enumerate(d):
        weight = weights[i] if basal else .08+q[i]**2
        blocks.append((value, weight, i+1))
        while len(blocks) >= 2 and blocks[-2][0] < blocks[-1][0]:
            hi, wb, end = blocks.pop()
            lo, wa, _ = blocks.pop()
            blocks.append(((lo*wa+hi*wb)/(wa+wb), wa+wb, end))
    smooth = np.empty_like(d)
    start = 0
    for value, _, end in blocks:
        smooth[start:end] = value
        start = end
    if basal:
        return smooth + .38*q**2*(d-smooth)
    return smooth + .38*q*q*(d-smooth)


def _base_predict(model, X):
    """Evaluate both operations before selecting rows. Never pool across the join."""
    (beta, gain, tables), low, slope = model
    x = np.asarray(X, dtype=np.float64)
    out = np.zeros(len(x))
    live = np.flatnonzero(x[:, _LIVE] > 0)
    if not len(live):
        return out
    live = live[np.argsort(x[live, _Z])]
    g = x[live]
    A, q = _design(g)
    room = .010+(.065+.21*(1.-q)+.44*(1.-g[:, _BASE_Q]))*g[:, _REF]

    def control(k):
        trust = _confidence(tables[k], g[:, _U], q, k == 1)
        delta = trust * (A @ (gain[k]*beta))
        return np.maximum(0., g[:, _GEO]+np.clip(delta, -room, room))

    standard = control(0)
    thin = _project(standard, q)
    remove = g[:, _UNSUPPORTED]
    active = remove > 0.
    if np.any(active):
        revised = _project(np.maximum(0., standard-remove), q)
        thin[active] = np.minimum(thin[active], revised[active])
    out[live] = thin

    select = (x[:, _NO_LOW] > 0.) & (x[:, _LIVE] > 0.)
    if select.any():
        # The basal anchor depends on the unmodified whole-tree projection.
        prior = np.zeros_like(out)
        prior[live] = _project(control(1), q, basal=True)
        prior = _adjust_scale(prior, x, low)
        prior = _basal_profile(prior, x, slope)
        out[select] = prior[select]
    return out


def _opposed_zone(data, order, heights, hs, axis, tangent, H, dbh, trend, start, bands):
    """Signed diametric innovations measured only on opposing exterior returns."""
    lo, hi = np.searchsorted(heights, (start, start+.45*bands))
    if hi <= lo:
        return 0., 0., 0, 0, 0
    ids = order[lo:hi]
    if len(ids) > 96000:
        ids = ids[np.linspace(0, len(ids)-1, 96000, dtype=np.int64)]
    p = np.asarray(data[ids], dtype=np.float64)
    z = p[:, 2]
    centre = np.column_stack([np.interp(z, hs, v) for v in axis.T])
    slope = np.column_stack([np.interp(z, hs, v) for v in tangent.T])
    uv = p[:, :2] - centre
    k = np.sqrt(1.+np.sum(slope*slope, axis=1))
    uv -= slope*(np.sum(uv*slope, axis=1)/(k*(1.+k)))[:, None]
    ref = dbh*_shape(z, H) + np.interp(z, hs, trend)*np.maximum(0., 1.-z/H)**.43
    e = np.hypot(uv[:, 0], uv[:, 1])-.5*ref
    keep = (np.abs(e) <= .045) & (ref > 0.)
    z, e, uv = z[keep], e[keep], uv[keep]
    sector = np.floor(np.arctan2(uv[:, 1], uv[:, 0])*(8./np.pi)).astype(int) % 16
    band = np.minimum(bands-1, np.floor((z-start)/.45).astype(int))
    code = 16*band+sector
    stop = np.r_[0, np.bincount(code, minlength=16*bands).cumsum()]
    ix = np.argsort(code, kind='stable')
    radial = np.full(16*bands, np.nan)
    for i in np.flatnonzero(np.diff(stop) >= 2):
        c = ix[stop[i]:stop[i+1]]
        if np.ptp(z[c]) < .030:
            continue
        mid = np.median(e[c])
        if np.median(np.abs(e[c]-mid)) <= .015:
            radial[i] = mid
    radial = radial.reshape(bands, 16)
    diam = radial[:, :8]+radial[:, 8:]
    seen = np.isfinite(diam)
    pairs = int(seen.sum())
    nb = int(seen.any(1).sum())
    nd = int(seen.any(0).sum())
    if pairs < 4 or nb < 3 or nd < 2:
        return 0., 0., pairs, nb, nd
    values = np.array([np.median(v[m]) for v, m in zip(diam, seen) if np.any(m)])
    central = float(np.median(values))
    spread = max(.008, 1.4826*float(np.median(np.abs(values-central))))
    return central, 1.253*spread/np.sqrt(nb), pairs, nb, nd


def _opposed_scale(lower, upper):
    """Combine independently supported exterior zones and discount disagreement."""
    x, sx = lower[:2]
    y, sy = upper[:2]
    if sx > 0. and sy > 0.:
        mean = .5*(x+y)
        noise = .5*np.sqrt(sx*sx + sy*sy + (x-y)**2)
    elif sx > 0.:
        mean, noise = x, sx
    else:
        mean, noise = y, sy
    return np.sign(mean)*max(0., abs(mean)-noise)


def _with_external_shift(X, shift=None):
    """Keep source flags last. Column 23 is the sole new value, in metres."""
    out = np.zeros((len(X), _WIDTH+1), dtype=np.float32)
    out[:, :_WIDTH-3] = X[:, :_WIDTH-3]
    out[:, -3:] = X[:, -3:]
    if shift is not None:
        out[:, _WIDTH-3] = shift
    return out


def _original_features(X):
    # Restore exactly the original 26 columns and their contiguous layout.
    x = np.asarray(X)
    return np.ascontiguousarray(np.concatenate((x[:, :_WIDTH-3], x[:, -3:]), axis=1))


def fit(rows, seed):
    """Keep the complete baseline group-isolated fit; the innovation is never fitted."""
    return _base_fit(((_original_features(x), y, group) for x, y, group in rows), seed)


def predict(model, X):
    """After the original computation, change only live NO heights in [4,9]."""
    x = np.asarray(X)
    out = _base_predict(model, _original_features(x))
    delta = x[:, _WIDTH-3].astype(np.float64)
    target = ((x[:, -2] > .5) & (x[:, _LIVE] > 0.) &
              (x[:, _Z] >= 4.) & (x[:, _Z] <= 9.) & (delta != 0.))
    out[target] = np.maximum(0., out[target]+delta[target])
    return out
