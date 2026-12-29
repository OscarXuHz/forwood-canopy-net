"""P's parent grid, metres. No archive, reference, roster or job dependencies."""
from pathlib import Path
import hashlib
import json
from importlib.resources import files
import numpy as np

def checked(path,sha):
    path=Path(path)
    with path.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=sha:raise ValueError(f'Fingerprint mismatch: {path.name}')
    return path

def params(name,sha):
    raw=files(__package__).joinpath(name).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=sha:raise ValueError(f'Fingerprint mismatch: {name}')
    return json.loads(raw)

def source(s):
    if s not in ('FI','NO','SE'):raise ValueError('Expected FI, NO or SE')
    return s

def curve(a,full=False):
    c=np.asarray(a,dtype=np.float64)
    if c.ndim!=2 or c.shape[1]!=2 or len(c)==0 or not np.isfinite(c).all():raise ValueError('Expected finite [z_m, diameter_m] pairs')
    z,d=c.T
    if min(z)<0 or max(z)>1000 or not (np.diff(z)>0).all() or min(d)<0 or max(d)>=2:
        raise ValueError('Invalid order, units or range')
    if full and (z[-1]!=int(z[-1]) or not np.array_equal(z,np.r_[.6,1.3,np.arange(2.,z[-1]+1)])):
        raise ValueError('C3 requires its complete grid: 0.6, 1.3, 2, ... including tail')
    return c

def seven(x):
    return np.array([float(f'{float(v):.7f}') for v in x])

def parent(z,p,stack_z,stack_p):
    """Produce pristine C3 from the parent's stored geometric v4 and B arrays."""
    a=curve(np.column_stack([z,p]),True)
    b=curve(np.column_stack([stack_z,stack_p]))
    ix=np.rint(10*a[:,0]).astype(int)
    if ix[-1]>=len(b) or not np.array_equal(b[ix,0],a[:,0]):
        raise ValueError('Expected B from the same tree on the original 0.1 m grid')
    # Match the seven-decimal boundary of base/rebuild.py then assemble.py.
    return np.column_stack([a[:,0],seven(.8*seven(a[:,1])+.2*b[ix,1])])

def zp(c):
    a=curve(c,True)
    return {'z':a[:,0].copy(),'p':a[:,1].copy()}
