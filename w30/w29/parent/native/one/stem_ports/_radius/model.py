"""Stem1 radius and scale. No label or split dependencies at inference."""
import argparse,csv,math,sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .geometry import extract,smooth

SEEDS=(122701,122702)
EPOCHS=72
BATCH=24




def features(a):
    # Channel-major radial raster projected at each height. Four tracks:
    # two normalized return histograms and two angular-coverage histograms.
    return np.hstack((a['img'].reshape(len(a['z']),-1),a['f'])).astype('f')

class Block(nn.Module):
    def __init__(self,width,dilation):
        super().__init__()
        self.d=dilation
        self.up=nn.Linear(width*3,width)
        self.ln=nn.LayerNorm(width)
        self.drop=nn.Dropout(.13)
    def forward(self,x,mask):
        # A dilated width-3 cross-correlation using matrix multiplication.
        n=x.shape[1]; d=self.d
        p=F.pad(x,(0,0,d,d))
        y=self.up(torch.cat((p[:,:n],x,p[:,2*d:]),dim=-1))
        return (x+.55*self.drop(F.silu(self.ln(y))))*mask

class RadiusNet(nn.Module):
    def __init__(self,nfeatures):
        super().__init__()
        self.image=nn.Sequential(nn.Linear(4*33,24),nn.SiLU(),nn.Dropout(.12))
        self.stem=nn.Sequential(nn.Linear(nfeatures-132+24,32),nn.LayerNorm(32),nn.SiLU())
        self.blocks=nn.ModuleList([Block(32,d) for d in (1,3,8,18,4,1)])
        self.head=nn.Sequential(nn.Linear(32,24),nn.SiLU(),nn.Linear(24,2))
    def forward(self,features,mask):
        x=self.stem(torch.cat((self.image(features[:,:,:132]),features[:,:,132:]),dim=2))*mask
        for b in self.blocks:x=b(x,mask)
        y=self.head(x)
        return 5*torch.tanh(y[:,:,0]/5),.11+F.softplus(y[:,:,1].clamp(-5,4))


def restore(folder):
    models=[]
    for seed in SEEDS:
        d=torch.load(Path(folder)/f'{seed}.pt',map_location='cpu',weights_only=True)
        assert d['seed']==seed
        m=RadiusNet(d['width'])
        m.load_state_dict(d['weights'])
        models.append(m.eval())
    return models

def grid_full(h):
    h=float(h)
    # Include native cloud top. Snap only sub-nanometre grid roundoff.
    if abs(10*h-round(10*h))<1e-8:h=round(10*h)/10
    return np.unique(np.r_[np.arange(6,10*(math.ceil(h)+1)+1)/10,h])

@torch.inference_mode()
def predict(a,models):
    z=a['z'];h=float(a['h']); g=a['g']
    x=torch.from_numpy(features(a))[None]
    mu=[];sigma=[]
    for m in models:
        d,s=m(x,torch.ones_like(x[:,:,:1]))
        mu.append(g+.01*d.numpy()[0].astype(float))
        sigma.append(.01*s.numpy()[0].astype(float))
    r=np.maximum(0.,np.mean(mu,axis=0))
    s=np.sqrt(np.mean(np.square(sigma),axis=0)+np.var(mu,axis=0))
    r[-1]=0.
    w=np.clip((.005/s)**2,.04,6.)
    w[-1]=200.
    pen=165.*np.clip((z[1:-1]-.9)/2,.012,1.)
    # Curvature smoothing with two soft monotonicity passes. Preserve butt flare.
    sm=smooth(r,w,pen)
    for _ in range(2):
        up=np.maximum(np.diff(sm),0)
        extra=3.*(np.r_[up>0,False].astype(float)+np.r_[False,up>0].astype(float))
        y=(r*w+extra*sm+1.5*(np.r_[up,0.]-np.r_[0.,up]))/(w+extra)
        sm=smooth(y,w+extra,pen)
    sm=np.maximum(0.,sm);sm[-1]=0.
    zg=grid_full(h)
    res=dict(Z=zg)
    for name,arr in dict(N=a['N'],G=g,R=r,S=sm,scale=s).items():
        res[name]=2*np.interp(zg,z,arr,right=0.)
    for name in ('q','count','occ','weight','raw','prior'):
        res[name]=np.interp(zg,z,a[name],right=0.)
    assert all(np.isfinite(v).all() for v in res.values())
    assert zg[0]==.6 and zg[-1]>=h and np.max(np.diff(zg))<.10000001
    return res

def infer_one(raw,tree,models):
    return predict(extract(raw,tree),models)
