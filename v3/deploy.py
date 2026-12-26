"""Frozen ensemble. No test point cloud can enter the fitting routines."""
import sys,os,io,hashlib,csv,zipfile,json
from pathlib import Path
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base/'base'))
from judge import fit_rule,predict
from train import N,manifest,np,torch,B,sha,version,model,query,seeds,source
import laspy
from submission import package
V2='0e00c062a3518464adeb5853396943fc36cba23f78552f8c5d9582a5e4c9ca0d'
BR='branch_references.csv'
ST='stem_references.csv'
slots=manifest['outer']
jobs=[f'{j}_{s}' for j in range(5) for s in seeds]
def save(path,d):
    temp=path.with_suffix('.pending')
    temp.write_text(json.dumps(d,allow_nan=False,sort_keys=True,indent=1))
    temp.replace(path)
def pack(path,**data):
    temp=path.with_suffix('.part')
    with temp.open('wb') as f:np.savez(f,**dict(sorted(data.items())))
    temp.replace(path)
def read(path):
    with np.load(path,allow_pickle=False) as a:return {k:a[k] for k in a.files}
def profile(z,path):
    a=laspy.read(io.BytesIO(z.read(path)),laz_backend=laspy.LazBackend.Lazrs).xyz
    a[:,:2]-=a[:,:2].mean(axis=0)
    return N.profile(a)
def prepare(inp,out):
    assert sha(inp)==N.check_sources()['input_sha256']
    with zipfile.ZipFile(inp) as z:
        gt={}
        raw=z.read(N.geometry.TRAIN+BR)
        assert hashlib.sha256(raw).hexdigest()==json.loads((base/'validation.json').read_text())['train_labels']
        for row in csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))):
            gt.setdefault(row['TreeID'],[]).append(float(row['Z']))
        assert sorted(gt)==sorted(sum(slots,[])) and len(gt)==189
        for k in sorted(gt):
            gt[k].sort()
            path=out/'features'/(k+'.npz')
            if path.exists():continue
            a,b,h,q=profile(z,N.geometry.TRAIN+'laz/'+k+'.laz')
            pack(path,stem=np.asarray(a),counts=b,h=h,q=q)
    save(out/'train.json',gt)
def load(out):
    D=json.loads((out/'train.json').read_text())
    R={}
    for k in sorted(D):
        a=read(out/'features'/(k+'.npz'))
        R[k]=a['stem'],a['counts'],float(a['h']),float(a['q'])
    return R,D
def fit_member(out,run,name):
    R,D=load(out)
    j,seed=map(int,name.split('_'))
    a,net=model(sorted(D),slots[j],R,D,seed)
    val=query(net,slots[j],R)
    pack(out/run/(name+'.npz'),**{'net_'+k:v.detach().numpy() for k,v in net.state_dict().items()},
         **{'val_'+k:v for k,v in val.items()},epoch=a.best_epoch)
def freeze(out,run):
    R,D=load(out)
    M={}
    for n in jobs:
        a=read(out/run/(n+'.npz'))
        j,s=map(int,n.split('_'))
        q={k[4:]:v for k,v in a.items() if k.startswith('val_')}
        assert sorted(q)==sorted(slots[j])
        M[j,s]=(None,q)
    params=fit_rule(R,D,M,slots,2)
    save(out/run/'lock.json',dict(params=params,models={n:sha(out/run/(n+'.npz')) for n in jobs},
                                 folds=sha(base/'base/folds.json'),train=sha(out/'train.json'),
                                 source={p.name:sha(p) for p in sorted(base.glob('*.py'))}))
def check_zip(path,v2,ids):
    assert sha(v2)==V2
    with zipfile.ZipFile(path) as z,zipfile.ZipFile(v2) as prev:
        assert z.namelist()==[BR,ST] and z.testzip() is None
        assert z.read(ST)==prev.read(ST) and len(z.read(ST).splitlines())==1710
        def no(z):return [line for line in z.read(BR).splitlines() if line.startswith(b'plot')]
        assert no(z)==no(prev)
        for name,cols in [(BR,['TreeID','Z','whorl_number']),(ST,['TreeID','Z','D'])]:
            data=csv.DictReader(io.StringIO(z.read(name).decode()))
            assert data.fieldnames==cols
            last={};num={}
            for row in data:
                k=row['TreeID'];h=float(row['Z'])
                assert k in ids and np.isfinite(h) and h>=0 and h>last.get(k,-1)
                last[k]=h;num[k]=num.get(k,0)+1
                if name==BR:assert int(row['whorl_number'])==num[k]
                else:assert 0<=float(row['D'])<2
            assert sorted(last)==ids and len(ids)==64
        return dict(trees=len(ids),branch_rows=len(z.read(BR).splitlines())-1,stem_rows=1709,stem_sha256=hashlib.sha256(z.read(ST)).hexdigest(),zip_sha256=sha(path))
def deploy(inp,out,v2):
    # Freeze both independent training runs and verify all weights before any query.
    assert sha(v2)==V2 and sha(inp)==N.check_sources()['input_sha256']
    assert sha(out/'a/lock.json')==sha(out/'b/lock.json')
    lock=json.loads((out/'a/lock.json').read_text())
    assert lock['source']=={p.name:sha(p) for p in sorted(base.glob('*.py'))}
    for n in jobs:
        assert lock['models'][n]==sha(out/'a'/(n+'.npz'))==sha(out/'b'/(n+'.npz'))
    print('LOCKED',sha(out/'a/lock.json'),lock['params'],flush=True)
    with zipfile.ZipFile(inp) as z:
        files={Path(n).stem:n for n in z.namelist() if '/test/laz/' in n and n.endswith('.laz')}
        ids=sorted(files)
        assert len(ids)==64 and not set(ids)&set(manifest['groups'])
        R={k:profile(z,files[k]) for k in ids}
    with zipfile.ZipFile(v2) as prior:
        stems={k:[] for k in ids}
        for row in csv.DictReader(io.StringIO(prior.read(ST).decode())):
            stems[row['TreeID']].append((float(row['Z']),float(row['D'])))
    # The queries are held fixed. The two replicas verify deterministic execution.
    tops={k:R[k][2] for k in ids}
    scores=[]
    for run in ('a','b'):
        M={}
        for n in jobs:
            arrays=read(out/run/(n+'.npz'))
            net=B.WhorlRingNet1D(B.TrainConfig.cpu_smoke().net_cfg)
            net.load_state_dict({k[4:]:torch.from_numpy(v) for k,v in arrays.items() if k.startswith('net_')})
            M[tuple(map(int,n.split('_')))]=({},query(net,ids,R))
        preds={k:predict(k,R,M,lock['params'],2) for k in ids}
        path=out/run/'canopy_whorl_night.zip'
        package(path,ids,preds,stems,tops)
        scores.append(check_zip(path,v2,ids))
    assert scores[0]==scores[1]
    path=out/'canopy_whorl_night.zip'
    path.write_bytes((out/'a'/path.name).read_bytes())
    assert sha(path)==scores[0]['zip_sha256']
    save(out/'receipt.json',dict(**scores[0],v2=V2,lock=sha(out/'a/lock.json'),input=sha(inp),rule=lock['params'],replica_equal=True))
if __name__=='__main__':
    assert __debug__
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    for k,v in N.check_sources()['dependencies'].items():assert version(k)==v
    mode,folder,*rest=sys.argv[1:]
    out=Path(folder)
    if mode=='prepare':prepare(Path(rest[0]),out)
    elif mode=='fit':fit_member(out,*rest)
    elif mode=='freeze':freeze(out,*rest)
    elif mode=='deploy':deploy(Path(rest[0]),out,Path(rest[1]))
    else:raise ValueError(mode)
