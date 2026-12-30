"""Use source-only pretraining followed by Swedish-only updates."""
from common import *
from model import Whorl,model_bytes,prob,restore,torch,F
import math
WIDTH=448
BATCH=5
def design(paths,stage):
    d=refs_for(paths)
    return {t:np.asarray(v,'d')*100 for t,v in d.items()}
def targets(y,pos,scale):
    # Position grid is in the unscaled scan. Distances and tolerances in scaled cm.
    gaps=np.searchsorted(y,pos)
    ext=np.r_[-np.inf,y,np.inf]
    dist=scale*np.minimum(pos-ext[gaps],ext[gaps+1]-pos)
    return np.column_stack([dist<=5+1e-7,np.exp(-.5*(dist/2.15)**2),dist<=10+1e-7,
                             pos<=y[-1]+5/scale]).astype('f')
def params_hash(m):
    h=hashlib.sha256()
    for name,v in m.state_dict().items():
        h.update(name.encode());h.update(v.detach().numpy().tobytes())
    return h.hexdigest()
def fit(net,paths,seed,steps,source):
    import support as metrics
    assert source in ('foreign','local')
    y=design(paths,source)
    X={t:np.load('cache/'+t+'.npy',allow_pickle=False,mmap_mode='c') for t in paths}
    pool={s:[t for t in paths if metrics.source(t)==s] for s in ['FI','NO','SE']}
    if source=='foreign':assert pool['FI'] and pool['NO'] and not pool['SE']
    else:assert pool['SE'] and not pool['FI'] and not pool['NO']
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.013,foreach=False)
    net.train()
    peak=.0022 if source=='foreign' else .00165
    z=np.arange(WIDTH)
    w=np.ones(WIDTH,dtype='f')
    w[:60]=np.linspace(.10,1,60)
    w[-60:]=w[:60][::-1]
    wt=torch.from_numpy((w/w.mean())[None,:,None])*torch.tensor([1.,.46,.19,.12])[None,None,:]
    windows=np.empty((BATCH,WIDTH,net.stem[1].in_channels),dtype='f')
    labels=np.empty((BATCH,WIDTH,4),dtype='f')
    history=[];draw=hashlib.sha256();uses={k:0 for k in paths}
    for step in range(steps):
        if step%100==0:guard()
        u=(step+1)/steps
        lr=peak*(.12+.88*u/.08 if u<.08 else .055+.945*(1+math.cos(math.pi*(u-.08)/.92))/2)
        for g in opt.param_groups:g['lr']=lr
        for b in range(BATCH):
            src=('FI' if rng.random()<.72 else 'NO') if source=='foreign' else 'SE'
            k=pool[src][rng.integers(len(pool[src]))];uses[k]+=1
            xx=X[k];sy=y[k]
            # Subcell translations and small height stretches; values beyond the crop
            # stay out of the loss through the fixed taper.
            if rng.random()<.5:
                scale=1.;start=int(rng.integers(0,len(xx)-WIDTH+1))
                pos=z+start
                windows[b]=xx[start:start+WIDTH]
            else:
                scale=rng.uniform(.92,1.08)
                start=rng.uniform(0,len(xx)-1-(WIDTH-1)/scale)
                pos=z/scale+start
                left=pos.astype(np.int32);right=np.minimum(left+1,len(xx)-1)
                a=(pos-left).astype('f')[:,None]
                windows[b]=(1-a)*xx[left]+a*xx[right]
            draw.update(k.encode());draw.update(np.asarray([start,scale],'<f8').tobytes())
            labels[b]=targets(sy,pos,scale)
        out=net(torch.from_numpy(windows))
        loss=(F.binary_cross_entropy_with_logits(out,torch.from_numpy(labels),reduction='none')*wt).sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step==0 or (step+1)%100==0 or step==steps-1:
            history.append([step+1,lr,float(loss.detach())])
    assert all(uses.values()) and sum(uses.values())==steps*BATCH
    return dict(draw_hash=draw.hexdigest(),steps=steps,seed=seed,train=paths,train_sha256=fingerprint(paths),
         labels_sha256=sha(json.dumps({k:v.tolist() for k,v in y.items()},sort_keys=True,separators=(',',':')).encode()),
         batches_per_tree=uses,training_loss_history=history,weights_sha256=params_hash(net),resources=guard())
