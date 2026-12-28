import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class Wrap(nn.Module):
    def __init__(self,a,b,k,s):
        super().__init__()
        self.w=k//2
        self.block=nn.Sequential(nn.Conv2d(a,b,k,stride=s,padding=(self.w,0),bias=False),nn.BatchNorm2d(b),nn.SiLU())
    def forward(self,x):
        return self.block(F.pad(x,(self.w,self.w,0,0),mode='circular'))
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.Sequential(Wrap(8,8,5,(2,3)),Wrap(8,12,3,(1,2)),Wrap(12,16,3,(1,2)))
        self.res=nn.ModuleList([nn.Sequential(nn.Conv1d(32,32,5,dilation=i,padding=2*i,bias=False),nn.BatchNorm1d(32),nn.SiLU(),nn.Dropout(.08)) for i in (1,2,4,8,16,1)])
        self.head=nn.Conv1d(32,1,1)
    def forward(self,x):
        y=self.enc(x)
        z=torch.cat([y.mean(3),y.amax(3)],1)
        for m in self.res:z=z+m(z)
        return F.interpolate(self.head(z),scale_factor=2,mode='linear',align_corners=False)[:,0,:x.size(2)]

def fit(seed,epochs,X,D):
    size=24
    votes=True
    sub=sorted(D)
    assert len(sub)==189 and set(X)==set(D)
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    Y={}
    for k in sub:
        n=X[k].shape[1]
        Y[k]=np.exp(-.5*((np.arange(n)[:,None]+.5-100*np.array(D[k]))/2)**2).max(1).astype('f')
    def batch(keys,aug):
        n=max(X[k].shape[1] for k in keys)
        x=np.zeros((len(keys),8,n,size),'f');y=np.full((len(keys),n),-1,'f')
        for i,k in enumerate(keys):
            a=X[k];l=a.shape[1]
            if aug:
                rot=int(rng.integers(size));flip=rng.random()<.5
                retain=rng.uniform(.65,1);start=int(rng.integers(size));width=max(1,round(int(rng.integers(4,20))*size/72)) if rng.random()<.5 else 0
                v=np.roll(a[:,:,::-1] if flip else a,rot,axis=2)
                thin=np.random.default_rng(seed+step*500+i)
                ticket=v[7].copy() if votes else None
                counts=np.expm1(v).round().clip(0,1e7).astype('i')
                v=np.log1p(thin.binomial(counts,retain)).astype('f')
                if votes:v[7]=ticket
                x[i,:,:l]=v
                x[i,:,:,np.arange(start,start+width)%size]=0
                y[i,:l]=Y[k]
            else:x[i,:,:l]=a
        return torch.from_numpy(x),torch.from_numpy(y)
    net=Net()
    opt=torch.optim.AdamW(net.parameters(),lr=.004)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,14,eta_min=.00025)
    step=0
    for ep in range(epochs):
        net.train()
        keys=rng.permutation(sub).tolist()
        for j in range(0,len(keys),6):
            x,y=batch(keys[j:j+6],True);step+=1
            logits=net(x);mask=y>=0
            loss=F.binary_cross_entropy_with_logits(logits[mask],y[mask],pos_weight=torch.tensor(5.))
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
        sched.step()

    return net.eval()

@torch.no_grad()
def infer(net,X):
    keys=sorted(X)
    pred={}
    for j in range(0,len(keys),6):
        ks=keys[j:j+6]
        x=np.zeros((len(ks),8,max(X[k].shape[1] for k in ks),24),'f')
        for i,k in enumerate(ks):
            x[i,:,:X[k].shape[1]]=X[k]
        for k,p in zip(ks,net(torch.from_numpy(x)).sigmoid().numpy()):
            pred[k]=p[:X[k].shape[1]].copy()
    return pred
