"""One deterministic exclusion-list fit per configuration. Never load scoring targets."""
from common import *
import numpy as np, torch
from torch.nn import functional as fn
from torch import optim
from views import path,views,variants
from net import new,kind,tensors,curves
from labels import truth
data={};grid={}
SEED=dict(B=122701,C=123101,D=123501,F=201227,G=211227,U=221227,R=221227,T=221227,H=221227,N=231227)
def seed_for(m,h):return SEED[m]+100*len(h)+int(key(h))
def load(m):
    for k in ids:
        data[k]={};grid[k]={}
        for v in variants(m):
            with np.load(path(k,v)) as a:
                grid[k][v]=a['z']
                data[k][v]=tensors(a,kind(m))
def target(z,r,scale):
    r=np.asarray(r)*scale
    padded=np.r_[-np.inf,r,np.inf]
    right=np.searchsorted(r,z)
    d=np.minimum(z-padded[right],padded[right+1]-z)
    return torch.from_numpy(np.stack([d<=.05+1e-9,np.exp(-.5*(d/.021)**2)]).astype('f'))
def config(m):
    return (1050,8,320,.0026) if m=='N' else {'C':(950,10,320,.0028),'D':(850,8,288,.0028)}[kind(m)]
def fit(task):
    m,h=task;tag=m+key(h)
    out=Path('raw')/(tag+'.npz');name=Path('weights')/(tag+'.pt')
    all_views=Path('raw_views')/(tag+'.npz')
    if out.exists() and name.exists() and all_views.exists():return 'cached'
    start=time.monotonic()
    seed=seed_for(m,h)
    torch.manual_seed(seed);torch.set_num_threads(1)
    rng=np.random.default_rng(seed)
    train,hold=members(h)
    refs=truth(train)
    net=new(m);steps,b,l,rate=config(m)
    vs=variants(m)
    y={(k,v):target(grid[k][v],refs[k],views[v][2]) for k in train for v in vs}
    w=np.array([(.7 if source(k)=='FI' else .3)/sum(source(j)==source(k) for j in train) for k in train])
    picks=rng.choice(train,(steps,b),p=w)
    view_indices=np.random.default_rng(seed+500000).integers(0,3,(steps,b))
    opt=optim.AdamW(net.parameters(),lr=rate,weight_decay=.015)
    sched=optim.lr_scheduler.OneCycleLR(opt,rate,total_steps=steps,pct_start=.12,div_factor=8.,final_div_factor=30.)
    losses=[]
    for i,keys in enumerate(picks):
        if i%40==0 and guard():raise RuntimeError('STOP')
        crops=[]
        for k,j in zip(keys,view_indices[i]):
            v=vs[j] if len(vs)>1 else 'O'
            crops.append((k,v,int(rng.integers(max(1,len(grid[k][v])-l+1)))))
        def crop(x,t):
            a=x[...,t:t+l]
            return a if a.size(-1)==l else fn.pad(a,(0,l-a.size(-1)))
        x=[torch.stack([crop(data[k][v][j],t) for k,v,t in crops]) for j in range(len(data[keys[0]]['O']))]
        label=torch.stack([crop(y[k,v],t) for k,v,t in crops])
        logit=net(*x)
        loss=fn.binary_cross_entropy_with_logits(logit[:,0],label[:,0])
        if kind(m)=='D':loss=loss+.5*fn.binary_cross_entropy_with_logits(logit[:,1],label[:,1])
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step();sched.step()
        if i%100==0:losses.append(round(float(loss.detach()),5))
    net.eval();pr={};pv={}
    for k in hold:
        pr[k],parts=curves(m,net,grid[k],data[k])
        assert len(pr[k])==len(grid[k]['O']) and np.isfinite(pr[k]).all()
        for v,p in parts.items():pv[k+'@'+v]=p
    tmp=name.with_suffix('.tmp.pt')
    torch.save(dict(state=net.state_dict(),train=train,hold=hold,seed=seed,method=m,steps=steps,views=vs),tmp)
    tmp.replace(name)
    for file,arrays in [(all_views,pv),(out,pr)]:
        tmp=file.with_suffix('.tmp.npz');np.savez(tmp,**arrays);tmp.replace(file)
    return round(time.monotonic()-start,1),seed,losses,len(pr)
if __name__=='__main__':
    assert not guard()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    for sub in ['raw','raw_views','weights']:Path(sub).mkdir(exist_ok=True)
    m=sys.argv[1]; assert m in 'FGURTHN' and len(m)==1
    load(m)
    batch(fit,[(m,h) for h in holds])
