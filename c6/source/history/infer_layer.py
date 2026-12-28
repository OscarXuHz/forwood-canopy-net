"""Reproduce the upstream L/P probabilities in a fresh process, using frozen fits."""
import sys,io
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'prior'))
sys.path.insert(0,str(ROOT/'prior'/'canopy_fusion_C2'))
from common import members
from geometry import xyz,transform
from views import variants,alter
from net import curves,new,kind,tensors
from pnet.geometry import features
from pnet.learn import predict
import torch
torch.set_num_threads(1);torch.set_num_interop_threads(1)
CACHE={}
def load(m,i):
    if (m,i) not in CACHE:
        params=torch.load(ROOT/'weights'/(m+str(i)+'.pt'),map_location='cpu',weights_only=True)
        assert params['method']==m and (params['train'],params['hold'])==members((i,))
        model=new(m);model.load_state_dict(params['state'])
        CACHE[m,i]=model.eval()
    return CACHE[m,i]
@torch.no_grad()
def forward(b,k,s):
    cloud=xyz(io.BytesIO(b))
    with np.load(ROOT/'weights/P.npz',allow_pickle=False) as fit:
        x,_=features(cloud,k,s)
        p=predict(dict(fit),x)[:,0]
    grids={};data={m:{} for m in 'CDFGHN'}
    for view in ('O','H1','H2'):
        f=transform(alter(cloud,view),s)
        grids[view]=f['z']
        for m,a in data.items():
            if view in variants(m):a[view]=tensors(f,kind(m))
    z=np.arange(int(np.ceil(cloud[:,2].max()*100))+1)/100
    assert np.max(abs(z-grids['O']))<1.e-12 and len(p)==len(z)
    parts={m:np.stack([curves(m,load(m,i),grids,a)[0] for i in range(5)]) for m,a in data.items()}
    l=np.mean([parts[m].mean(axis=0,dtype='f8').astype('f') for m in 'CDFGHN'],axis=0,dtype='f8')
    return dict(L=l,P=p,q=.5*(l+p),z=z)
