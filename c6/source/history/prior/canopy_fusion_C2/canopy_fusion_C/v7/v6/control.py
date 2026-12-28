"""Rebuild a locked v4 baseline from official unlabeled scans and its 15 fitted networks."""
from pathlib import Path
import hashlib,json,sys,zipfile,os
from importlib.metadata import version
HERE=Path(__file__).resolve().parent
V3=HERE/'v4/v3'
sys.path.insert(0,str(V3))
import deploy as d
from judge import decode
from deploy import np,torch,sha,BR,ST,N,source
from submission import package
DATA='e31b324172cc3125f0456c6a0668b00b2cf1681112a5a0c62cb9dd5292b2f461'
LOCK='f6df6aa49ff8c8def44814bd4cef43f510370266ebfa00ee444d3d2b66463c14'
V4='c0c53bb0501c4eca24aee5c5cfbb413ad8fffecea9eff1ccdd24fc3ed4f4bf25'
EPOCHS='a062409420994cffcb3bef8c94b3ff482ad111c0d941ad83f45334bb73b63e5a'
RULE={'FI':dict(prob_threshold=.5,min_distance_m=.14),'SE':dict(prob_threshold=.4,min_distance_m=.12)}
def setup():
    if not __debug__: raise RuntimeError('enable assertions')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for k,v in N.check_sources()['dependencies'].items():
        assert version(k)==v,(k,version(k),v)
    assert sha(HERE/'epochs.json')==EPOCHS
def load_json(p):return json.loads(p.read_text())
def digest(b):return hashlib.sha256(b).hexdigest()
def read_base(path):
    assert sha(path)==V4
    with zipfile.ZipFile(path) as z:
        assert z.namelist()==[BR,ST] and z.testzip() is None
        br,st=z.read(BR),z.read(ST)
    lines=br.splitlines(keepends=True)
    assert lines[0]==b'TreeID,Z,whorl_number\n' and len(st.splitlines())==1710
    rows={}
    for line in lines[1:]:
        rows.setdefault(line.split(b',')[0].decode(),[]).append(line)
    assert len(rows)==64 and sum(source(k)=='NO' for k in rows)==7
    return rows,st
def valid(x,k,R):
    assert x.dtype.kind=='f' and x.shape==(R[k][1].shape[1],) and x.size>0,k
    assert np.isfinite(x).all() and 0<=x.min()<=x.max()<=1,k
def format_rows(k,heights):
    return [f'{k},{z:.6f},{i}\n'.encode() for i,z in enumerate(heights,1)]
def prepare(dataset,base,models,out):
    setup()
    assert sha(dataset)==DATA and sha(models/'lock.json')==LOCK
    lock=load_json(models/'lock.json')
    assert lock['source']=={p.name:sha(p) for p in V3.glob('*.py')}
    assert lock['folds']==sha(V3/'base/folds.json') and lock['params']==RULE
    assert sorted(d.jobs)==sorted(lock['models']) and len(d.jobs)==15
    for n in d.jobs:assert sha(models/(n+'.npz'))==lock['models'][n],n
    rows,stem=read_base(base)
    out.mkdir(parents=True,exist_ok=False)
    print('locked',LOCK,RULE,flush=True)
    with zipfile.ZipFile(dataset) as z:
        prefix='ST_WhorlDetection_StemEstimation/test/laz/'
        names=[n for n in z.namelist() if n.startswith(prefix) and n.endswith('.laz')]
        ids=sorted(rows)
        assert sorted(names)==[prefix+k+'.laz' for k in ids]
        assert not set(ids).intersection(d.manifest['groups'])
        R={k:d.profile(z,prefix+k+'.laz') for k in ids}
    print('profiles',len(R),flush=True)
    nets=[]
    for n in d.jobs:
        weights=d.read(models/(n+'.npz'))
        net=d.B.WhorlRingNet1D(d.B.TrainConfig.cpu_smoke().net_cfg)
        net.load_state_dict({k[4:]:torch.from_numpy(v) for k,v in weights.items() if k.startswith('net_')},strict=True)
        nets.append(d.query(net,ids,R))
    arrays={}
    for k in ids:
        p=np.mean([q[k] for q in nets],axis=0)
        valid(p,k,R)
        if source(k)!='NO':
            assert format_rows(k,decode(k,p,RULE[source(k)],R))==rows[k],k
        a,b,h,q=R[k]
        arrays.update({k+'_stem':np.asarray(a),k+'_counts':b,k+'_h':h,k+'_q':q,k+'_old':p})
    d.pack(out/'control.npz',**arrays)
    receipt=dict(dataset=DATA,lock=LOCK,v4=V4,models=lock['models'],params=RULE,control=sha(out/'control.npz'),
                 fi_se_matched=57,stem_sha256=digest(stem),epochs=EPOCHS)
    d.save(out/'control.json',receipt)
    print('15 networks, 64 scans, 57 FI/SE exact matches',receipt['control'],flush=True)
if __name__=='__main__':
    assert len(sys.argv)==5
    prepare(*[Path(p).resolve() for p in sys.argv[1:]])
