"""Calibrate X on the five held training plots. Predict Sweden from full-training weights."""
from common import *
from representation import matrix
from fit import fit
from expected import decode,calibrated
def mean3(curves):
    assert len(curves)==3
    return np.mean(curves,axis=0,dtype=np.float64)
def combine(lp,t):
    assert lp.ndim==1 and lp.shape==t.shape
    assert all(np.isfinite(v).all() and np.all((v>=0)&(v<=1)) for v in (lp,t))
    return (2.*lp+t)/3.
def calibrate():
    ids=subset(('SE',));assert len(ids)==25
    curves={}
    audit={}
    for tree in ids:
        i=fold(tree)
        blocks=[Path('T')/str(i)/str(seed) for seed in SEEDS]
        for b in blocks:
            r=read(b/'training.json')
            assert r['omit']==i and r['pre']['train']==subset(('FI','NO'),i)
            assert r['T']['train']==subset(('SE',),i)
            assert all(fold(u)!=i for u in r['T']['train']+r['pre']['train'])
        v=load('oof/'+tree+'.npz')
        q=mean3([load(b/(tree+'.npz'))['p'] for b in blocks])
        p=combine(v['q'],q)
        curves[tree]=v['z'],p
        store('calibration/'+tree+'.npz',T=q,LP=v['q'],X=p)
        audit[tree]={k:sha(a.astype('<f8').tobytes()) for k,a in [('T',q),('LP',v['q']),('X',p)]}
    cfg=fit(curves,refs_for(ids),'SE','A',read(SRC/'policy.json')['SE']['comb'])
    assert cfg['n']==25
    save('calibration/config.json',cfg)
    save('calibration/inputs.json',audit)
@lru_cache(None)
def networks():
    from model import deterministic,restore
    deterministic()
    return [restore(Path('T/full')/str(seed)/'model.npz',423) for seed in SEEDS]
def predict_one(raw,old,cfg):
    from model import prob
    x,cols,_=matrix(xyz(raw))
    assert len(cols)==423
    seeds=np.stack([prob(m,x) for m in networks()])
    t=mean3(seeds)
    p=combine(old,t)
    z=np.arange(len(p))/100.
    return dict(z=z,T=t,seeds=seeds,LP=old,X=p,calibrated=calibrated(z,p,cfg),points=np.asarray(decode(z,p,cfg)))
def run(t):
    guard()
    old=load('LP/'+t+'.npz')
    result=predict_one(member(t,TEST),old['q'],read('calibration/config.json'))
    store('SE/'+t+'.npz',**result)
    return len(result['points'])
if __name__=='__main__':
    if sys.argv[1]=='fit':
        calibrate()
    else:
        assert sys.argv[1]=='predict'
        batch(run,[t for t in QUERY if source(t)=='SE'])
