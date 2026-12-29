"""Every fit is from scratch. No scores, early stopping or trial choices."""
from common import *
from representation import matrix

def extract(t):
    guard()
    raw=member(t,BASE)
    x,cols,_=matrix(xyz(raw))
    assert x.shape[1]==423
    p=Path('cache')/(t+'.npy')
    with p.open('xb') as w:np.save(w,x)
    return dict(scan=sha(raw),features=digest(p),schema=sha(json.dumps(cols).encode()),n=len(x))
def train(job):
    from trainer import fit,Whorl,torch,params_hash,model_bytes,prob,restore
    from model import deterministic
    if not getattr(train,'ready',False):
        deterministic()
        train.ready=True
    h,seed=job
    foreign,local=subset(('FI','NO'),h),subset(('SE',),h)
    held_ids=held(('SE',),h)
    assert not {plot(t) for t in foreign+local}&{plot(t) for t in held_ids}
    name=Path('T')/('full' if h<0 else str(h))/str(seed)
    name.mkdir(exist_ok=False,parents=True)
    torch.manual_seed(seed)
    net=Whorl(423)
    pre=fit(net,foreign,seed+100,900,'foreign')
    write(name/'pre.npz',model_bytes(net))
    tuned=fit(net,local,seed+200,320,'local')
    write(name/'model.npz',model_bytes(net))
    testnet=restore(name/'model.npz',423)
    assert params_hash(testnet)==tuned['weights_sha256']
    for t in held_ids:
        x=np.load('cache/'+t+'.npy',allow_pickle=False)
        store(name/(t+'.npz'),p=prob(testnet,x))
    save(name/'training.json',dict(seed=seed,omit=h,pre=pre,T=tuned))
    print('final T weights',h,seed,tuned['weights_sha256'],flush=True)
    return tuned['weights_sha256']
def main():
    Path('cache').mkdir()
    features=dict(zip(IDS,batch(extract,IDS)))
    assert len(set(v['schema'] for v in features.values()))==1
    save('features.json',features)
    jobs=[(j,sd) for j in range(-1,5) for sd in SEEDS]
    assert len(set(batch(train,jobs)))==18
if __name__=='__main__':main()
