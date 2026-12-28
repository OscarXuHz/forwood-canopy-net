"""N1. Single-cloud geometry and the label-free probability/point pipeline."""
from pathlib import Path
import math
import numpy as np
from scipy.ndimage import gaussian_filter1d as blur
from scipy.special import expit, logit
import laspy
import torch
from torch import nn

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)


def cloud(stream):
    d = laspy.read(stream, laz_backend=laspy.LazBackend.Lazrs)
    xyz = d.xyz
    assert np.isfinite(xyz).all() and xyz.shape[0] > 0
    def attr(key, default):
        if key in d.point_format.dimension_names:
            return np.asarray(d[key]).astype(np.float64)
        return np.full(len(xyz), default, dtype=float)
    return np.column_stack((xyz, attr('classification', 0), attr('intensity', 0),
                            attr('return_number', 1), attr('number_of_returns', 1)))


def axis(a, zgrid):
    """Robust locally circular stem sections followed by axial smoothing."""
    stem = a[a[:, 3] == 4, :3]
    if len(stem) < 24:
        stem = a[:, :3]
    stem = stem[np.argsort(stem[:, 2], kind='stable')]
    knots = np.arange(0, zgrid[-1]+0.42, 0.40)
    sections = np.full((len(knots), 3), np.nan)
    for i, h in enumerate(knots):
        lo, hi = np.searchsorted(stem[:, 2], [h-0.43, h+0.43])
        xy = stem[lo:hi, :2]
        if len(xy) < 12:
            continue
        ll, uu = np.percentile(xy, [4, 96], axis=0)
        xy0 = (ll+uu)*0.5
        r0 = np.clip(np.median(np.linalg.norm(xy-xy0, axis=1)), 0.012, 0.43)
        prior = np.r_[xy0, r0]
        s = prior.copy()
        for scale in (0.080, 0.045, 0.030, 0.020, 0.018):
            d = xy-s[:2]
            r = np.maximum(1.e-5, np.linalg.norm(d, axis=1))
            e = r - s[2]
            w = 1/(1+(e/scale)**2)
            j = np.column_stack((d/r[:, None], np.ones(len(xy))))
            jw = j.T*w
            lam = np.diag([0.013, 0.013, 0.02])*max(w.sum(), 10)
            s += np.linalg.solve(jw@j+lam, jw@e + lam@(prior-s))
            s[2] = np.clip(s[2], 0.008, 0.48)
        sections[i] = s
    good = np.isfinite(sections[:, 2])
    if not good.any():
        sections[:] = [*np.median(stem[:, :2], axis=0), 0.10]
        good[:] = True
    curves = []
    for j, width in enumerate((1.1, 1.1, 1.8)):
        raw = np.interp(knots, knots[good], sections[good, j])
        pilot = blur(raw, 1.6, mode='nearest')
        clip = 0.045 if j != 2 else 0.025
        fine = blur(pilot+np.clip(raw-pilot, -clip, clip), width, mode='nearest')
        curves.append(np.interp(zgrid, knots, fine))
    return np.stack(curves, axis=1)


def features(a, zgrid, cfg):
    """All distances are in metres. No ID or population statistic is used."""
    n = len(zgrid)
    x, y, z, cls, inten, ret, nret = a.T
    center = axis(a, zgrid)
    cx, cy, r = [np.interp(z, zgrid, b) for b in center.T]
    x, y = x-cx, y-cy
    rho = np.hypot(x, y)
    gap = rho-r
    sec = np.floor(np.mod(np.arctan2(y, x), 2*np.pi)*(16/(2*np.pi))).astype(int) % 16
    zi = np.clip(np.rint(z*100).astype(int), 0, n-1)
    stem = cls == 4
    dead = cls == 6
    live = ~(stem | dead)
    side = ~stem
    out = []
    def density(mask, weight=None, sd=1.7):
        v = np.bincount(zi[mask], None if weight is None else weight[mask], minlength=n)
        return blur(v.astype(float), sd, mode='constant')
    def channels(v):
        # Keep local relief even under large changes in visibility.
        back = blur(v, 19, mode='nearest')
        out.extend([np.log1p(v*5), (v-back)/np.sqrt(back+0.15)])
    def polar(ix, angle, width):
        h = np.bincount(ix*16+angle, minlength=n*16).reshape(n, 16)
        return blur(h.astype(float), width, axis=0, mode='constant')
    top = zgrid[-1]
    rad = center[:, 2]
    out.extend([zgrid, top-zgrid, zgrid/max(0.01, top), rad, np.full(n, top),
                np.minimum(zgrid, 5), np.minimum(top-zgrid, 5)])
    for m in (stem, dead, live, side):
        v = density(m)
        channels(v)
        out.append(np.log1p(blur(v, 55, mode='nearest')*5))
    for m in (stem & (gap > 0.018), stem & (gap < -0.02),
              side & (gap <= 0.026), dead & (gap < 0.18), live & (gap < 0.18),
              side & (rho < 0.24), side & (rho < 0.4), side & (rho < 0.65),
              side & (gap >= 0.55), (nret > 1) & side, (ret > 1) & side):
        channels(density(m))
    # Collar shape and reflective properties, conditioned on the same stem.
    q = np.percentile(inten, [15, 50, 85])
    relative = np.clip((inten-q[1])/max(1., q[2]-q[0]), -2, 2)
    for m in (stem, side & (gap < 0.25), side & (gap >= 0.25)):
        v = density(m, sd=2.8)
        out.append(density(m, relative, sd=2.8)/(v+0.18))
    for w in (np.clip(gap, -0.06, 0.06), np.minimum(np.abs(gap), 0.06)):
        v = density(stem, w, sd=2.4)/(density(stem, sd=2.4)+0.12)
        out.extend([v, v-blur(v, 23)])
    for lo, hi in ((-10, 0.04), (0.04, 0.095), (0.095, 0.17),
                   (0.17, 0.28), (0.28, 0.45), (0.45, 0.8), (0.8, 2.0)):
        m = side & (gap > lo) & (gap <= hi)
        h = polar(zi[m], sec[m], 2.0)
        channels(h.sum(1))
        occ = -np.expm1(-h*4)
        out.extend([occ.sum(1), np.log1p(h.max(1)*5)])
    # Back-project several plausible inclinations to the surface. A response in
    # adjacent radial bands of the same azimuth supports an actual branch.
    rings = [(side & (gap > lo) & (gap <= hi)) for lo, hi in
             ((-0.06, 0.09), (0.09, 0.205), (0.205, 0.46))]
    for m in cfg['slopes']:
        stacks = []
        for mask, width in zip(rings, (2.1, 2.9, 4.2)):
            ix = np.rint(100*(z[mask]-m*np.maximum(0, gap[mask]))).astype(int)
            keep = (ix >= 0) & (ix < n)
            h = polar(ix[keep], sec[mask][keep], width)
            stacks.append(-np.expm1(-h*6))
        h0, h1, h2 = stacks
        def widen(v):
            return np.maximum(v, 0.6*np.maximum(np.roll(v, 1, 1), np.roll(v, -1, 1)))
        strength = h0*widen(h1)+h1*widen(h2)
        v = strength.sum(1)
        out.extend((v, v-blur(v, 20), strength.max(1),
                    (h1+h2).sum(1), (h0*widen(h1)*widen(h2)).sum(1)))
    X = np.asarray(out, dtype=np.float32).T.copy()
    assert X.shape[0] == n and np.isfinite(X).all()
    return X


def grid(a):
    return np.arange(math.ceil(float(a[:, 2].max())*100)+1, dtype=np.float64)/100


class Residual(nn.Module):
    def __init__(self, cfg, dil):
        super().__init__()
        c, k = cfg['channels'], cfg['kernel']
        self.path = nn.Sequential(
            nn.Conv1d(c, c, k, padding=dil*(k//2), dilation=dil, bias=False),
            nn.BatchNorm1d(c), nn.SiLU(), nn.Dropout1d(cfg['dropout']),
            nn.Conv1d(c, c, 1, bias=False), nn.BatchNorm1d(c))
        nn.init.constant_(self.path[-1].weight, 0.4)

    def forward(self, x):
        return x+self.path(x)


class Network(nn.Module):
    def __init__(self, nfeat, cfg):
        super().__init__()
        c = cfg['channels']
        self.net = nn.Sequential(nn.Conv1d(nfeat, c, 1, bias=False),
                    nn.BatchNorm1d(c), nn.SiLU(),
                    *(Residual(cfg, d) for d in cfg['dilations']),
                    nn.BatchNorm1d(c), nn.SiLU(), nn.Conv1d(c, 2, 1))
        with torch.no_grad():
            self.net[-1].bias.copy_(torch.tensor([-1.7, -2.5]))

    def forward(self, x):
        return self.net(x)


def standard(X, mu, sd):
    return np.clip((X-mu)/sd, -6., 6.).astype(np.float32)


def raw_predict(X, model):
    x = torch.from_numpy(standard(X, model['mu'].numpy(), model['sd'].numpy()).T.copy())[None]
    pred = []
    with torch.inference_mode():
        for state in model['members']:
            net = Network(X.shape[1], model['plan'])
            net.load_state_dict(state, strict=True)
            net.eval()
            pred.append(torch.sigmoid(net(x)[0, 0]).numpy().astype(np.float64))
    return np.mean(pred, axis=0)


def calibrated(p, theta):
    return expit(theta[0]*logit(np.clip(p, 1.e-6, 1.-1.e-6))+theta[1])


def decode(p, gap, scale):
    """Fractional programming with exact 1-D weighted interval scheduling."""
    n = len(p)
    count = max(1.e-9, float(p.sum())*scale/10.5)
    q = 0.25
    weights = p.tolist()
    for _ in range(50):
        best = [0.0]*(n+1)
        take = bytearray(n)
        for j, value in enumerate(weights):
            alt = value-q+(best[j+1-gap] if j+1 >= gap else 0.)
            if alt > best[j]:
                best[j+1], take[j] = alt, 1
            else:
                best[j+1] = best[j]
        j = n-1
        chosen = []
        while j >= 0:
            if take[j]:
                chosen.append(j)
                j -= gap
            else:
                j -= 1
        newq = sum(weights[j] for j in chosen)/(count+len(chosen))
        if abs(newq-q) < 1.e-11 and chosen:
            return np.asarray(chosen[::-1], dtype=np.float64)/100
        q = newq
    raise RuntimeError('no convergence in N1 interval decoder')


def infer(stream, model):
    a = cloud(stream)
    z = grid(a)
    raw = raw_predict(features(a, z, model['plan']), model)
    p = calibrated(raw, model['calibration'])
    points = decode(p, *model['decoder'])
    return dict(z=z, raw=raw, p=p, points=points)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='N1 single Norway LAZ inference, no reference files.')
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--laz', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    model = torch.load(args.model, map_location='cpu', weights_only=True)
    with args.laz.open('rb') as stream:
        result = infer(stream, model)
    with args.out.open('xb') as fp:
        np.savez_compressed(fp, **result)
    print(len(result['z']), len(result['points']))
