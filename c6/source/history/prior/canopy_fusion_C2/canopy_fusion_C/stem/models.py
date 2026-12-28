"""Fit on training identifiers only. Inference consumes a feature map, no references."""
import numpy as np
from design import nearby
import torch
from torch import nn
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)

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
def rows(data,refs,pairs):
    assert set(data)==set(refs)
    targets=[]
    for i,t in enumerate(data):
        for z,v in pairs(refs[t]):
            if z<=float(data[t]['H'])+.01:
                a=min(z*5,len(data[t]['z'])-1)
                targets.append((i,int(a),min(int(a)+1,len(data[t]['z'])-1),a-int(a),v))
    tr,a,b,u,y=map(np.array,zip(*targets))
    return tr.astype(int),a.astype(int),b.astype(int),u,y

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

def gather(maps,key,idx):
    tr,a,b,u,y=idx
    off=np.cumsum([0]+[len(m[key]) for m in maps[:-1]])
    flat=np.concatenate([m[key] for m in maps])
    share=u[:,None] if flat.ndim>1 else u
    return flat[a+off[tr]]*(1-share)+flat[b+off[tr]]*share

def ridge(x,y,alpha,robust):
    w=np.ones(len(y))
    for _ in range(4 if robust else 1):
        A=x.T*w
        beta=np.linalg.solve(A@x+alpha*np.eye(x.shape[1]),A@y)
        w=1/np.sqrt(1+((x@beta-y)/.014)**2)
    return beta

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

def nnfit(c,idx,st):
    # tree-batched training at physical heights, context available along the entire tree.
    tr,a,b,u,y=idx
    pad=max(len(m['X']) for m in c)+32
    X=np.stack([np.pad(m['X'],((0,pad-len(m['X'])),(0,0)),mode='edge') for m in c])
    X=torch.tensor(X.transpose(0,2,1).copy(),dtype=torch.float32)
    target=np.zeros((len(c),pad)); count=np.zeros_like(target)
    for l in range(len(c)):
        j=tr==l
        target[l,:j.sum()]=y[j];count[l,:j.sum()]=1.
    aa=np.zeros_like(count,dtype=int);bb=aa.copy();frac=np.zeros_like(count)
    aa[count>0]=a; bb[count>0]=b; frac[count>0]=u
    def tensor(x):return torch.as_tensor(x,dtype=torch.float32)
    aa=torch.tensor(aa); bb=torch.tensor(bb); frac=tensor(frac); mask=tensor(count)
    for kind in NETS:
        ref='mu' if kind=='direct' else 'root'
        k=0.033 if kind=='direct' else .017
        t=target.copy(); t[count>0]-=gather(c,ref,idx); t=tensor(t/k)
        for s in SEEDS:
            torch.manual_seed(s)
            rng=np.random.default_rng(s)
            net=Profile(X.shape[1],kind)
            opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.036,foreach=False)
            for step in range(1,max(SNAP)+1):
                if step in (140,260):
                    for g in opt.param_groups:g['lr']*=.48
                ix=torch.tensor(rng.choice(len(c),min(16,len(c)),replace=False))
                yp=net(X[ix])
                pred=yp.gather(1,aa[ix])*(1-frac[ix])+yp.gather(1,bb[ix])*frac[ix]
                e=(pred-t[ix])*mask[ix]
                # Pseudo-Huber with a broad quadratic core; preserve medium outliers.
                loss=(2.25*(torch.sqrt(1+e.square()/2.25)-1)).sum()/mask[ix].sum()
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
                if step in SNAP:
                    for name,w in net.state_dict().items():
                        st[f'{kind}.{step}.{s}.{name}']=w.detach().numpy().copy()
        print('trained',kind,flush=True)

def fit(data,refs,pairs):
    idx=rows(data,refs,pairs); y=idx[-1]
    st={}
    for k in ['X','slim']:
        f=np.concatenate([m[k] for m in data.values()])
        st[k+'_mean']=f.mean(0);st[k+'_std']=np.maximum(1e-6,f.std(0))
    rng=np.random.default_rng(577)
    p=len(st['X_mean'])
    st['P']=rng.normal(size=(p,600))/np.sqrt(p)
    st['b']=rng.normal(size=600)*.32
    c=[coords(m,st) for m in data.values()]
    for k,(feature,offset,alpha,robust) in RIDGE.items():
        xx=gather(c,feature,idx); yy=y-gather(c,offset,idx)
        st[k]=ridge(xx,yy,alpha,robust)
    nnfit(c,idx,st)
    assert all(np.isfinite(v).all() for v in st.values())
    return st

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
