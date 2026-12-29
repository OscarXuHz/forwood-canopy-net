"""X2, a single whorl-conditioned correction to a C3 grid. No label or roster imports."""
from pathlib import Path
import json
import math
import numpy as np

NAMES = ('remaining', 'remaining_fraction', 'pace', 'late_vs_early',
         'ahead_density', 'behind_density', 'tightness', 'concentration',
         'end_distance', 'last_chance', 'in_window', 'knot', 'knot_side')
VERSION = 'X2-whorl-mass-1'


def rows(source, c3, H=None, whorl=None):
    """Emit only eligible heights. Probability arrays begin at 0 cm. All lengths in metres."""
    assert source in ('FI', 'NO', 'SE')
    curve = dict(c3)
    assert len(curve) == len(c3) and list(curve) == sorted(curve)
    assert all(math.isfinite(z) and 0 <= d < 2 for z, d in c3)
    if source != 'FI':
        return {}
    assert H is not None and 0 < H < 100 and 1.3 in curve
    event, p, tail = (np.asarray(whorl[name], dtype=np.float64)
                      for name in ('event', 'p', 'counted'))
    n = math.ceil(H * 100) + 1
    assert all(a.shape == (n,) and a.min() >= 0 and a.max() <= 1 for a in (event, p, tail))
    assert np.max(event - p) < 1e-7 and np.max(p - tail) < 1e-7
    assert np.max(np.diff(tail)) < 1e-7
    # Whorl1 counted[j] = P(last >= j-5). No observed terminal height is used.
    last = float(tail[6:].sum() / 100)
    pos = np.arange(n, dtype=float) / 100
    m = float(event.sum())
    cumulative = np.r_[0., np.cumsum(event)]
    # A soft interval count provides an observable spatial clock, not a biological age.
    def mass(lo, hi):
        i, j = np.searchsorted(pos, [lo, hi])
        return float(cumulative[j] - cumulative[i])
    ans = {}
    for z, d in c3:
        if z < 6 or z > H - .50 or d <= 0:
            continue
        j = int(round(z * 100))
        assert abs(j / 100 - z) < 1e-9
        above = mass(z, H + 1.)
        pre = mass(z - 2., z)
        post = mass(z, z + 2.)
        wide = mass(z - 3., z + 3.)
        delta = pos - z
        smooth = np.exp(-.5 * (delta / 1.45)**2)
        kernel = np.exp(-.5 * (delta / .064)**2)
        # Weight concentrated, well-localized event mass by the probability of a nearby event.
        certainty = float(np.dot(event * smooth, p) / (.5 + np.dot(event, smooth)))
        fraction = (above + .5) / (m + 1.)
        local = float(np.dot(kernel, event))
        side = float(np.dot(kernel * (delta / .064), event))
        # Count contrast vs. steady accumulation along the visible profile.
        pace = above - m * (1. - z / H)
        depth = np.clip((last - z) / 6., -1., 2.)
        feat = np.array([above / 12., fraction, pace / 5., (post - pre) / 3.,
                         post / 5., pre / 5., (mass(z - .60, z + .60) - .20 * wide) / 2.,
                         certainty, depth, tail[j], p[j], local, side])
        u = (z / H - .60) / .25
        v = (d - .140) / .070
        # These nuisance inputs can only remove predictable variation from whorl features.
        nuisance = np.array([1., u, (H - 25.) / 5., (z - 15.) / 6., v,
                             (curve[1.3] - .245) / .065, u * u, v * v, u * v])
        upper = float(np.clip((z - 10.) / 8., 0., 1.))
        ans[z] = (feat, nuisance, upper)
    return ans


def design(entries, projection, scale):
    f, a, u = (np.asarray(v, dtype=float) for v in zip(*entries))
    contrast = np.clip((f - a @ projection) / scale, -3., 3.)
    return np.column_stack([contrast, contrast * (u[:, None] - .5) * 1.2])


def fit(entries, target_mm, group):
    """Fixed robust ridge on out-of-block training contrasts. No external standardization."""
    f, a, u = (np.asarray(v, dtype=float) for v in zip(*entries))
    y = np.asarray(target_mm, dtype=float)
    assert len(f) == len(y) == len(group) and len(set(group)) >= 2
    assert np.isfinite(y).all() and np.isfinite(f).all() and np.isfinite(a).all()
    # Inverse square-root group mass prevents a single large stand from setting the fit.
    weights = .55 + .45 * u
    totals = {g: weights[np.asarray(group) == g].sum() for g in sorted(set(group))}
    weights /= np.sqrt([totals[g] for g in group])
    weights /= weights.sum()
    penalty = np.diag([0.] + [.016] * (a.shape[1] - 1))
    proj = np.linalg.solve((a.T * weights) @ a + penalty, (a.T * weights) @ f)
    scale = np.maximum(np.sqrt(weights @ ((f - a @ proj)**2)), .055)
    x = design(entries, proj, scale)
    beta = np.zeros(x.shape[1])
    for _ in range(6):
        w = weights / np.sqrt(1. + ((y - x @ beta) / 18.)**2)
        beta = np.linalg.solve((x.T * w) @ x + .52 * np.eye(len(beta)), x.T @ (w * y))
    return dict(version=VERSION, features=list(NAMES), projection=proj.tolist(), scale=scale.tolist(),
                beta=beta.tolist(), n=len(y), groups=sorted(set(group)))


def load_model(path=None):
    file = Path(path) if path else Path(__file__).with_name('deployment.json')
    obj = json.loads(file.read_text())
    assert obj['version'] == VERSION and obj['features'] == list(NAMES)
    return obj


def predict(source, c3, H=None, whorl=None, model=None):
    """c3 iterable of (z_m, diameter_m). FI uses event,p,counted from Whorl1 before decoding."""
    c3 = [(float(z), float(d)) for z, d in c3]
    fields = rows(source, c3, H, whorl)
    if not fields:
        return c3
    if model is None:
        model = load_model()
    assert model['version'] == VERSION and model['features'] == list(NAMES)
    x = design(list(fields.values()), np.asarray(model['projection']), np.asarray(model['scale']))
    shifts = np.clip(x @ np.asarray(model['beta']), -7.5, 7.5)
    assert np.isfinite(shifts).all()
    delta = dict(zip(fields, shifts))
    return [(z, float(format(max(0., d + delta[z] / 1000.), '.7f')) if z in delta else d)
            for z, d in c3]


def predict_laz(source, c3, payload, whorl_infer, whorl_model, model=None):
    """Whorl1's unchanged infer module, loaded model and one approved unlabelled cloud in bytes."""
    if source != 'FI':
        return predict(source, c3)
    # Whorl1 selects acquisition by string pattern. A constant numeric key denotes FI.
    result, meta = whorl_infer.predict_laz(whorl_model, '0', payload)
    return predict(source, c3, meta['maxZ'], result, model)
