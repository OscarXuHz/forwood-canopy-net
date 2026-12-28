import numpy as np, torch, time, os, sys
from common import *
from models import Detector, tensors, predict
from labels import truth
from torch.nn import functional as TF
from torch import optim
data={}
grid={}
def load(m):
    for k in ids:
        with np.load('feat/'+k+'.npz') as d:
            grid[k]=d['z']
            data[k]=tensors(d,m) if len(grid[k]) else None
def target(k,r):
    z=grid[k]
    right=np.searchsorted(r,z)
    padded=np.r_[-np.inf,r,np.inf]
    delta=np.minimum(z-padded[right],padded[right+1]-z)
    return torch.from_numpy(np.stack([delta<=.05+1e-9,np.exp(-.5*(delta/.021)**2)]).astype('f'))
def fit(task):
    m,h=task
    tag=m+key(h)
    out=Path('raw')/(tag+'.npz')
    name=Path('weights')/(tag+'.pt')
    if out.exists() and name.exists():return 'cached'
    start=time.monotonic()
    seed=122701+int(key(h))+{'B':0,'C':400,'D':800}[m]+len(h)*100
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    rng=np.random.default_rng(seed)
    train,hold=members(h)
    refs=truth(train)
    model=Detector(m)
    steps,b,l,rate={'B':(650,12,192,.003),'C':(950,10,320,.0028),'D':(850,8,288,.0028)}[m]
    # Equal sampling of trees within source, 30 percent SE. Never use labels to select crops.
    tr=[k for k in train if data[k] is not None]
    y={k:target(k,refs[k]) for k in tr}
    w=np.array([(.7 if source(k)=='FI' else .3)/sum(source(j)==source(k) for j in tr) for k in tr])
    picks=rng.choice(tr,(steps,b),p=w)
    opt=optim.AdamW(model.parameters(),lr=rate,weight_decay=.015)
    sched=optim.lr_scheduler.OneCycleLR(opt,rate,total_steps=steps,pct_start=.12,div_factor=8.,final_div_factor=30.)
    losses=[]
    for i,keys in enumerate(picks):
        if i%40==0 and guard():
            torch.save(dict(state=model.state_dict(),i=i,seed=seed,train=train),Path('weights')/(tag+'.interrupted.pt'))
            raise RuntimeError('dispatch stopped, partial fit saved; deterministic restart required')
        starts=[int(rng.integers(max(1,len(grid[k])-l+1))) for k in keys]
        def crop(x,t):
            a=x[...,t:t+l]
            return a if a.size(-1)==l else TF.pad(a,(0,l-a.size(-1)))
        x=[torch.stack([crop(data[k][j],t) for k,t in zip(keys,starts)]) for j in range(len(data[keys[0]]))]
        label=torch.stack([crop(y[k],t) for k,t in zip(keys,starts)])
        logit=model(*x)
        loss=TF.binary_cross_entropy_with_logits(logit[:,0],label[:,0])
        if m=='D':loss=loss+.5*TF.binary_cross_entropy_with_logits(logit[:,1],label[:,1])
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
        opt.step();sched.step()
        if i%100==0:losses.append(round(float(loss.detach()),5))
    model.eval()
    pr={k:predict(model,data[k]) for k in hold}
    assert all(len(v)==len(grid[k]) and np.isfinite(v).all() for k,v in pr.items())
    tmp=name.with_suffix('.tmp.pt')
    torch.save(dict(state=model.state_dict(),train=train,hold=hold,seed=seed,method=m,steps=steps),tmp)
    tmp.replace(name)
    tmp=out.with_suffix('.tmp.npz'); np.savez(tmp,**pr);tmp.replace(out)
    return round(time.monotonic()-start,1),losses,len(pr)
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    assert not guard()
    for sub in ['raw','weights']:Path(sub).mkdir(exist_ok=True)
    Path('raw/splits.json').write_text(json.dumps(design(),indent=1))
    m=sys.argv[1]; load(m)
    np.savez('raw/grid.npz',**grid)
    batch(fit,[(m,h) for h in holds])
