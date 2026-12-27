import os, sys, json, time, hashlib, io, csv, zipfile
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace
import nested as N
from nested import np,source,manifest,group,separate,sha
import torch, branches as B
import whorl_net.train_eval as te
from whorl_net.splits import TreeSplit
from metrics import f1,SOURCES
from importlib.metadata import version
root=Path.home()/'forwood_2026'
seeds=(2026,3026,4026)
def env():
    assert os.sched_getaffinity(0) in ({18},{23})
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    meta=N.check_sources()
    assert sha(N.here/'joint/branches.py')=='d2ff5aa686d8913cdbbf56182f270c7ee33c5e9e0768e63dbbda644c901e8ca8'
    for k,v in meta['dependencies'].items():assert version(k)==v
def load():
    with zipfile.ZipFile(root/'ST_WhorlDetection_StemEstimation_v2.zip') as z:
        raw=z.read(N.geometry.TRAIN+'branch_references.csv')
    D={}; R={}
    for row in csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))):
        D.setdefault(row['TreeID'],[]).append(float(row['Z']))
    for v in D.values():v.sort()
    path=root/'round3/net/train.npz'
    assert sha(path)==manifest['train_sha256']
    with np.load(path,allow_pickle=False) as a:
        for i,k in enumerate(a['ids'].tolist()):
            assert k in D
            R[k]=(a[f'{i}stem'],a[f'{i}counts'],float(a[f'{i}H']),float(a[f'{i}q']))
    assert sorted(R)==sorted(D)==sorted(manifest['groups'])==sorted(sum(manifest['outer'],[])) and len(D)==189
    return R,D,hashlib.sha256(raw).hexdigest()
def sample(k,R,D=None):
    return B.sample_from_profile_output(k,R[k],gt_whorls_m=D[k]) if D is not None else B.sample_from_profile_output(k,R[k])
def model(train,iv,R,D,seed):
    assert sorted(train)==sorted(D)
    cfg=replace(B.TrainConfig.cpu_smoke(),batch_size=10,epochs=14,seed=seed)
    orig=te.inner_stratified_split
    if iv:
        sub=sorted(set(train)-set(iv))
        separate(sub,iv)
        def reserved(keys,**kw):
            assert sorted(keys)==sorted(train)
            return TreeSplit('group',tuple(sub),tuple(sorted(iv)))
        te.inner_stratified_split=reserved
    try:
        a=te.train_single_split('deployment',[sample(k,R,D) for k in sorted(train)],cfg=cfg,seed_offset=0)
    finally:te.inner_stratified_split=orig
    if iv:assert sorted(iv)==list(a.inner_val_ids)
    net=B.WhorlRingNet1D(a.net_cfg)
    net.load_state_dict(a.model_state_dict)
    return a,net
def query(net,ids,R):
    return B.predict_probabilities(net,[sample(k,R) for k in sorted(ids)],device=torch.device('cpu'),batch_size=10)
def task(name):
    f,j,seed=map(int,name.split('_'))
    R,D,h=load()
    val=sorted(manifest['outer'][f]);train=sorted(set(D)-set(val))
    separate(train,val)
    iv=sorted(manifest['inner'][f][j]) if j>=0 else []
    a,net=model(train,iv,R,{k:D[k] for k in train},seed)
    p=query(net,val,R)
    if iv:p.update(query(net,iv,R))
    meta=dict(f=f,j=j,seed=seed,outer=val,sub=list(a.inner_train_ids),iv=list(a.inner_val_ids),epoch=a.best_epoch,
              prob_threshold=a.prob_threshold,min_distance_m=a.min_distance_m,labels=h)
    assert set(meta['sub']).isdisjoint(meta['iv']) and sorted(meta['sub']+meta['iv'])==train
    assert all(np.isfinite(v).all() and v.ndim==1 and min(v)>=0 and max(v)<=1 for v in p.values())
    return meta,p
def save(out,name):
    start=time.monotonic()
    meta,p=task(name)
    tmp=out/(name+'.part')
    with tmp.open('wb') as stream:np.savez(stream,meta=json.dumps(meta,sort_keys=True),**dict(sorted(p.items())))
    tmp.replace(out/(name+'.npz'))
    print(name,meta['epoch'],meta['prob_threshold'],round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':
    env()
    save(Path(sys.argv[1]),sys.argv[2])
