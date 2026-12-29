"""Fit on training identifiers only. Inference consumes a feature map, no references."""
import numpy as np
from .design import nearby
import torch
from torch import nn




RIDGE={
    'taper':('A','mu',10.,False),
    'anchors':('B','mu',6.,False),
    'shape':('B','root',30.,False),
    'bias':('L','root',150.,False),
    'strong':('L','root',1200.,True),
    'kernel':('R','root',280.,False),
    'robust':('R','root',650.,True)
}
NETS=['point','seq','direct']
SNAP=(60,170,340)
SEEDS=(4242,31129,88133,12027)
COLS=['geo','loose','tight','root',*RIDGE]+[k+str(e) for k in NETS for e in SNAP]+['ordered','ordered_seq','ordered_direct']

def coords(m,st):
    def normalized(k):
        return np.clip((m[k]-st[k+'_mean'])/st[k+'_std'],-4.,4.)
    X=normalized('X')
    slim=normalized('slim')
    A,B=m['A'],m['B']
    L=np.column_stack([B,X,*[v*slim for v in m['src']],slim*m['z'][:,None]/m['H'],
                       slim*slim*.3,slim*(1-m['X'][:,16:17])])
    R=np.maximum(X@st['P']+st['b'],0)
    return dict(A=A,B=B,L=L,R=np.column_stack([L,R]),X=X,
                root=m['root'],mu=m['mu'])



class Layer(nn.Module):
    def __init__(self,c,k,d):
        super().__init__()
        self.net=nn.Sequential(nn.Conv1d(c,c,k,dilation=d,padding=d*(k//2),padding_mode='replicate'),
                               nn.SiLU(),nn.Dropout1d(.10),nn.Conv1d(c,c,1))
    def forward(self,x):
        return x+.52*self.net(x)
class Profile(nn.Module):
    def __init__(self,p,kind):
        super().__init__()
        c=32
        rate=[1,3,8,15] if kind!='point' else [1,1]
        k=1 if kind=='point' else 3
        self.net=nn.Sequential(nn.Conv1d(p,c,1),nn.SiLU(),nn.Dropout1d(.06),
                   *[Layer(c,k,d) for d in rate],nn.SiLU(),nn.Conv1d(c,1,1))
    def forward(self,x):
        return self.net(x)[:,0]



def instantiate(st):
    ans={}
    for k in NETS:
        for e in SNAP:
            seq=[]
            for s in SEEDS:
                net=Profile(len(st['X_mean']),k)
                net.load_state_dict({n:torch.as_tensor(st[f'{k}.{e}.{s}.{n}']) for n in net.state_dict()})
                seq.append(net.eval())
            ans[k+str(e)]=seq
    return ans

def ordered(x):
    # Pooled adjacent violators for a descending curve.
    stack=[]
    for v in x:
        stack.append((v,1))
        while len(stack)>1 and stack[-2][0]<stack[-1][0]:
            b,m=stack.pop(); a,n=stack.pop()
            stack.append(((a*n+b*m)/(n+m),n+m))
    return np.repeat(*zip(*stack))

@torch.no_grad()
def predict(m,st,nets):
    c=coords(m,st); H=float(m['H'])
    curves={k:m[k] for k in ('loose','tight','root')}
    for k,(feature,offset,*_) in RIDGE.items():
        curves[k]=c[offset]+np.clip(c[feature]@st[k],-.14,.14)
    X=torch.tensor(c['X'].T[None].copy(),dtype=torch.float32)
    for k,seq in nets.items():
        direct=k.startswith('direct')
        add=np.mean([net(X)[0].numpy() for net in seq],axis=0)*(.033 if direct else .017)
        curves[k]=c['mu' if direct else 'root']+np.clip(add,-.15,.15)
    for k,base in [('ordered','root'),('ordered_seq','seq170'),('ordered_direct','direct170')]:
        curves[k]=ordered(nearby(curves[base],1.45))
    zz=m['grid']
    def full(y):
        val=np.interp(zz,m['z'],y)
        val*=np.clip((H-zz)/.27,0.,1.)
        return np.clip(val,0.,1.2)
    out=np.column_stack([m['geo']]+[full(curves[k]) for k in COLS[1:]])
    assert np.isfinite(out).all() and (out>=0).all()
    return out
