"""Model N. CPU, single thread. Data and inference routines have no label dependency."""
from io import BytesIO
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import laspy
import geometry_j as geo
from method_j import hit

SEEDS=(122719,122720,122721)
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)

def channels(raw,g):
    p=laspy.read(BytesIO(raw),laz_backend=laspy.LazBackend.Lazrs)
    x,y,h=p.xyz.T
    z=g['z']
    n=len(z)
    i=np.rint(100*h).astype(int).clip(0,n-1)
    a=np.asarray(p.classification)==4
    b=np.isin(np.asarray(p.classification),[5,6])
    dx,dy=x-g['cx'][i],y-g['cy'][i]
    d=np.hypot(dx,dy)-g['wall'][i]
    def hist(mask,w=None):
        return np.bincount(i[mask],weights=None if w is None else w[mask],minlength=n).astype(float)
    def coverage(mask):
        sec=np.floor(24*(np.arctan2(dy,dx)+np.pi)/(2*np.pi)).astype(int)%24
        counts=np.bincount((i*24+sec)[mask],minlength=24*n).reshape(n,24)
        return (1-np.exp(-geo.smooth(counts.astype(float),2)*5)).sum(1)
    radial=[hist(m&(d>=lo)&(d<hi)) for m in (a,b)
            for lo,hi in [(-.06,.02),(.02,.07),(.07,.16),(.16,.32)]]
    radial.extend([coverage(m) for m in [a&(d>.025),b&(d<.35),b&(d>=.35)]])
    for slope in (-.45,0,.45,.90):
        mask=(a|b)&(d>.01)&(d<.32)
        idx=np.rint(100*(h[mask]-slope*d[mask])).astype(int).clip(0,n-1)
        radial.append(np.bincount(idx,minlength=n))
    c=np.column_stack([g['curves'],np.log1p(g['extra']),np.log1p(np.column_stack(radial))])
    coarse=geo.smooth(c,72)
    xx=[]
    for s in (3,9,19):
        v=geo.smooth(c,s)-coarse
        xx.append(v/np.sqrt(geo.smooth(v*v,88)+.035**2))
    u=z/g['H']
    xx += [coarse[:,[0,1,3,4,5,6,7,10]]/2, u, u**2, g['wall']*6,
           np.full_like(z,g['H']/30), np.exp(-z/2), np.exp(-(g['H']-z)/2),
           np.minimum(z/4,1), np.maximum(0,2-z)]
    x=np.column_stack(xx).clip(-4,4).astype('float32')
    assert np.isfinite(x).all()
    return torch.from_numpy(x.T.copy())

class Block(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.body=nn.Sequential(nn.Conv1d(20,20,5,dilation=d,padding=2*d,padding_mode='reflect'),
                                nn.SiLU(),nn.Dropout1d(.17),nn.Conv1d(20,20,1))
    def forward(self,x):
        return x+self.body(x)

class Net(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.layers=nn.Sequential(nn.Dropout1d(.12),nn.Conv1d(n,20,1),nn.SiLU(),
                                  Block(2),Block(5),Block(11),nn.Conv1d(20,1,1))
    def forward(self,x):
        return self.layers(x).squeeze(1)-1.25

def learn(train,refs,data,seed):
    torch.manual_seed(seed)
    rng=np.random.Generator(np.random.PCG64(seed))
    net=Net(data[train[0]].shape[0])
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.035,foreach=False)
    samples=[]
    for t in train:
        x=data[t]
        z=np.arange(x.shape[1])/100
        y=torch.tensor(hit(z,refs[t]),dtype=torch.float32)
        end=int(np.sum(z<=max(refs[t])+.05+1e-9))
        assert end>=384
        samples.append((F.pad(x,(40,40),mode='reflect'),y,end))
    for step in range(180):
        if step in (120,160):
            opt.param_groups[0]['lr']*=.4
        xx,yy=[],[]
        for j in rng.integers(len(train),size=6):
            x,y,end=samples[j]
            k=rng.integers(0,end-384+1)
            xx.append(x[:,k:k+464])
            yy.append(y[k:k+384])
        opt.zero_grad(set_to_none=True)
        logit=net(torch.stack(xx))[:,40:-40]
        loss=F.binary_cross_entropy_with_logits(logit,torch.stack(yy))
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step()
    return net.eval()

@torch.no_grad()
def predict(net,x):
    return torch.sigmoid(net(x.unsqueeze(0))).numpy()[0].astype(float)

def export(net):
    return {k:v.detach().cpu().numpy() for k,v in net.state_dict().items()}

def restore(params):
    model=Net(params['layers.1.weight'].shape[1])
    model.load_state_dict({k:torch.from_numpy(v) for k,v in params.items()},strict=True)
    return model.eval()
