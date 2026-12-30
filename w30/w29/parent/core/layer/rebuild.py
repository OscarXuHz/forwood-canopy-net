"""Frozen L folds, P fits on each training membership. No cross-group normalization."""
from support import *
from geometry import xyz,transform
from views import variants,alter
from pnet.geometry import features
from pnet.common import targets
from pnet.learn import fit,predict
HERE=Path(__file__).resolve().parent
def pfeatures(t):
    guard()
    x,dims=features(xyz(io.BytesIO(member(t,BASE))),t,source(t))
    assert list(dims)==[10,78,183]
    with (Path('pcache')/(t+'.npy')).open('xb') as f:np.save(f,x)
    return len(x)
def train(h):
    ids=subset(('FI','SE'),h)
    tr=[t for t in ids if fold(t)==h]
    assert not tr
    X={t:np.load('pcache/'+t+'.npy',mmap_mode='r',allow_pickle=False) for t in ids}
    ref=refs_for(ids)
    y={t:targets(len(X[t]),ref[t]) for t in ids}
    model=fit(ids,X,y,'P',183)
    if h<0:assert int(model['random_seed'])==406614556 and len(ids)==156
    store('P/'+str(h)+'.npz',**model)
    return {'omit':h,'seed':int(model['random_seed']),'train_hash':fingerprint(ids),'n':len(ids)}
@lru_cache(None)
def model(m,h):
    from net import new
    import torch
    net=new(m)
    a=load(HERE/'checkpoints'/(m+str(h)+'.npz'))
    net.load_state_dict({k:torch.from_numpy(x) for k,x in a.items()},strict=True)
    return net.eval()
def run(job):
    import torch
    from net import curves,kind,tensors
    guard()
    t,part=job
    s=source(t)
    assert s in ('FI','SE')
    h=fold(t) if part==BASE else -1
    cloud=xyz(io.BytesIO(member(t,part)))
    if h>=0:
        x=np.load('pcache/'+t+'.npy',allow_pickle=False)
    else:x,_=features(cloud,t,s)
    p=predict(load('P/'+str(h)+'.npz'),x)[:,0]
    parts={};grids={};data={m:{} for m in 'CDFGHN'}
    for v in ('O','H1','H2'):
        f=transform(alter(cloud,v),s)
        grids[v]=f['z']
        for m,d in data.items():
            if v in variants(m):d[v]=tensors(f,kind(m))
    z=np.arange(int(np.ceil(cloud[:,2].max()*100))+1)/100
    assert len(p)==len(z) and np.max(abs(grids['O']-z))<1e-12
    with torch.no_grad():
        for m,d in data.items():
            parts[m]=np.stack([curves(m,model(m,i),grids,d)[0] for i in (range(5) if h<0 else [h])])
    layer=np.mean([parts[m].mean(axis=0,dtype='f8').astype('f') for m in 'CDFGHN'],axis=0,dtype='f8')
    q=.5*(layer+p)
    assert np.all((q>=0)&(q<=1))
    store(('oof/' if h>=0 else 'LP/')+t+'.npz',z=z,l=layer,p=p,q=q,**parts)
    return len(q)
if __name__=='__main__':
    if sys.argv[1]=='fit':
        Path('pcache').mkdir()
        batch(pfeatures,subset(('FI','SE')))
        save('P/log.json',batch(train,range(-1,5)))
    else:
        assert sys.argv[1] in ('held','predict')
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        batch(run,[(t,BASE) for t in subset(('SE',))] if sys.argv[1]=='held' else [(t,TEST) for t in QUERY if source(t)!='NO'])
