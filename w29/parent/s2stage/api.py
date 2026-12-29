"""Load the five exact outer suites once. Use only the caller's raw LAZ and heights."""
import hashlib
import io
import json
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

import numpy as np
import torch
from . import _network as net

_SEEDS = (1228021, 1228022, 1228023)
_INDEX_SHA = 'f97d0320ace7f1118d45655916efd29fea2dbd086576d82c3fd9c697ff04ea38'


def configure():
    """Select the original single-threaded CPU settings at process start."""
    if torch.get_num_threads() != 1:
        torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def _index():
    b = files(__package__).joinpath('receipts.json').read_bytes()
    if hashlib.sha256(b).hexdigest() != _INDEX_SHA:
        raise ValueError('S2 receipt mismatch')
    return json.loads(b)


def _load_seed(data, rec, seed):
    if hashlib.sha256(data).hexdigest() != rec['sha256'][f'{seed}.pt']:
        raise ValueError('S2 weight SHA-256 mismatch')
    obj = torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)
    if (obj['seed'], obj['steps'], obj['train_sha256']) != (seed, 410, rec['train_sha256']):
        raise ValueError('S2 seed, step or fit identity mismatch')
    model = net.build()
    model.load_state_dict(obj['state'], strict=True)
    if not all(torch.isfinite(t).all().item() for t in model.state_dict().values()):
        raise ValueError('Invalid S2 checkpoint')
    return model.eval()


def _load_fold(outer, weights=None):
    if type(outer) is not int or outer not in range(5):
        raise ValueError('Unknown outer block')
    rec = _index()[str(outer)]
    root = files(__package__).joinpath('weights') if weights is None else Path(weights)
    # Model construction initializes temporary tensors. Restore the caller's CPU RNG.
    with torch.random.fork_rng(devices=[]):
        return tuple(_load_seed(root.joinpath(str(outer)).joinpath(f'{s}.pt').read_bytes(), rec, s)
                     for s in _SEEDS)


@dataclass(frozen=True)
class _Ensemble:
    folds: tuple


def load(weights=None):
    """Load all 15 locked checkpoints from the package or weights/{0,1,2,3,4}."""
    return _Ensemble(tuple(_load_fold(o, weights) for o in range(5)))


def _features(src, laz_bytes):
    if src not in ('FI', 'NO', 'SE'):
        raise ValueError('Source must be FI, NO or SE')
    if not isinstance(laz_bytes, (bytes, bytearray, memoryview)):
        raise TypeError('Expected LAZ bytes')
    return net.extract(net.read_laz(laz_bytes, src), src)


def _grid(z):
    z = np.asarray(z, dtype=np.float64)
    if (z.ndim != 1 or len(z) < 3 or not np.isfinite(z).all() or z[-1] > 1000 or
            z[-1] != int(z[-1]) or not np.array_equal(z, np.r_[.6, 1.3, np.arange(2., z[-1]+1)])):
        raise ValueError('Expected the complete C3 height grid in metres')
    return z


def _align(raw, c3_z):
    z = _grid(c3_z)
    if len(raw) < len(z) or not np.array_equal(raw[:len(z), 0], z):
        raise ValueError('Insufficient S2 height coverage')
    return raw[:len(z)].copy()


def _one(fold, features):
    if len(fold) != 3:
        raise ValueError('A full three-seed fold is required')
    a = net.profile(fold, features)
    _grid(a[:, 0])
    if not np.isfinite(a).all() or np.min(a[:, 1]) < 0 or np.max(a[:, 1]) >= 2:
        raise ValueError('Invalid diameter')
    return a


def profile(src, laz_bytes, models):
    """All original grid heights, including the zero tail, and ensemble diameters."""
    if not isinstance(models, _Ensemble) or len(models.folds) != 5:
        raise TypeError('Use the complete result of s2stage.load()')
    f = _features(src, laz_bytes)
    curves = [_one(suite, f) for suite in models.folds]
    z = curves[0][:, 0]
    if any(not np.array_equal(a[:, 0], z) for a in curves[1:]):
        raise ValueError('Inconsistent height grids')
    d = np.mean(np.stack([a[:, 1] for a in curves]), axis=0, dtype=np.float64)
    return np.column_stack((z, d))


def predict(c3_z, src, laz_bytes, models):
    """Use the parent's complete height grid. No C3 diameters or rounding."""
    return _align(profile(src, laz_bytes, models), _grid(c3_z))


def predict_arrays(c3_z, src, laz_bytes, models):
    z, p = predict(c3_z, src, laz_bytes, models).T
    return {'z': z.copy(), 'p': p.copy()}
