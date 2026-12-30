"""W2 FI inference. External dependency x1fi is only needed to generate L, P and W."""
from functools import lru_cache
from pathlib import Path
import hashlib,json
import numpy as np
from .common import ROOT,xyz
from .interface import read_model,combine,member_mean
from .representation import matrix
from .model import torch,prob
from .expected import decode

@lru_cache(maxsize=1)
def configure():
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    b=(ROOT/'config.json').read_bytes()
    if hashlib.sha256(b).hexdigest()!=CONFIG_SHA256:raise ValueError('W2 configuration changed')
    cfg=json.loads(b)
    if [r['seed'] for r in cfg['models']]!=[122824,122825,122826] or len(cfg['schema'])!=423:
        raise ValueError('W2 schema or seed order changed')
    nets=tuple(read_model(s,423,ROOT) for s in cfg['models'])
    return cfg,nets

def transfer(raw):
    cfg,nets=configure()
    x,names,_=matrix(xyz(raw))
    if names!=cfg['schema']:raise ValueError('feature schema mismatch')
    return member_mean([prob(m,x) for m in nets])

def from_prior(raw,prior,*,decode_points=True):
    """Use raw LAZ bytes with the read-only x1fi.components mapping or a matching NPZ."""
    if any(k not in prior for k in ('z','L','P','W')):
        raise ValueError('W2 needs z, L, P and W separately')
    z0=np.asarray(prior['z'],dtype='d')
    L,P,W=(np.asarray(prior[k],dtype='d') for k in ('L','P','W'))
    z=np.arange(z0.size,dtype='d')/100.
    if z0.shape!=z.shape or not np.allclose(z,z0,atol=1.e-12,rtol=0.) or L.shape!=z.shape:
        raise ValueError('expected an unshifted 1 cm grid')
    T=transfer(raw)
    p=combine(L,P,W,T)
    out=dict(z=z,T=T,p=p)
    if decode_points:out['points_m']=np.asarray(decode(z,p,configure()[0]['calibration']),dtype='d')
    return out

def predict(tree,raw,*,decode_points=True):
    """Single-tree entry. Pass the original numeric FI identifier for P's random seed."""
    if not isinstance(tree,str) or not tree.isdigit():raise ValueError('FI string tree ID required')
    configure()
    import x1fi
    x1fi.configure()
    return from_prior(raw,x1fi.components(tree,raw),decode_points=decode_points)

CONFIG_SHA256='a6af3df7b23736a575976afec3fdd8416233796a8510325767fce7e80d81309b'
