"""X1 Finland. One unlabelled LAZ at a time. All heights are metres above the original zero."""
from pathlib import Path
from functools import lru_cache
import io
import laspy
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
METHODS='CDFGHN'

def configure():
    """Use a fresh CPU worker. Safe after another single-threaded component initialized PyTorch."""
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)

def _grid(xyz):
    if not len(xyz) or not np.isfinite(xyz).all() or xyz[:,2].max()<=0:
        raise ValueError('Expected a nonempty finite tree with positive maximum height')
    return np.arange(int(np.ceil(xyz[:,2].max()*100))+1)/100.

def _curve(p,z):
    a=np.asarray(p,dtype='d')
    if a.shape!=z.shape or not np.isfinite(a).all() or a.min()<0 or a.max()>1:
        raise ValueError('Invalid probability or inconsistent centimetre grid')
    return a

def _npz(file):
    with np.load(file,allow_pickle=False) as a:return dict(a)

@lru_cache(None)
def _network(m,i):
    from .layer.net import new
    net=new(m)
    params=_npz(ROOT/'layer/checkpoints'/f'{m}{i}.npz')
    net.load_state_dict({k:torch.from_numpy(a) for k,a in params.items()},strict=True)
    return net.eval()

@lru_cache(None)
def _renewal():
    from .fi.infer import load_model
    return load_model(ROOT/'fi')

@torch.no_grad()
def components(tree,raw):
    """Return separate uncalibrated L, P, W (Whorl1) and original C4, on z."""
    from .layer.geometry import xyz,transform
    from .layer.net import curves,tensors,kind
    from .layer.views import variants,alter
    from .layer.pnet.geometry import features
    from .layer.pnet.learn import predict as head
    from .fi.infer import predict_laz
    if not isinstance(tree,str) or not tree.isascii() or not tree.isdigit():
        raise ValueError('Provide the original Finnish numeric tree ID as a string')
    cloud=xyz(io.BytesIO(raw))
    z=_grid(cloud)
    x,dims=features(cloud,tree,'FI')
    if list(dims)!=[10,78,183]:raise ValueError('P schema mismatch')
    P=_curve(head(_npz(ROOT/'layer/P.npz'),x)[:,0],z)
    grids={}
    data={m:{} for m in METHODS}
    for v in ('O','H1','H2'):
        f=transform(alter(cloud,v),'FI')
        grids[v]=f['z']
        for m,d in data.items():
            if v in variants(m):d[v]=tensors(f,kind(m))
    if not np.allclose(z,grids['O'],atol=1e-12,rtol=0):raise ValueError('L grid mismatch')
    members=[]
    for m,d in data.items():
        preds=np.stack([curves(m,_network(m,i),grids,d)[0] for i in range(5)])
        members.append(preds.mean(axis=0,dtype='f8').astype('f'))
    L=_curve(np.mean(members,axis=0,dtype='f8'),z)
    w,_=predict_laz(_renewal(),tree,raw)
    W=_curve(w['p'],z)
    return dict(z=z,L=L,P=P,W=W,C4=.75*(.5*(L+P))+.25*W)
