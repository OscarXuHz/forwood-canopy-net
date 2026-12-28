"""Deterministic, training-only cylinder fitting followed by unlabeled inference."""
import csv,hashlib,io,json,platform,sys,time,zipfile
from importlib.metadata import version
from pathlib import Path
from statistics import median
inp,out,control,epochs=map(Path,sys.argv[1:])
sys.path.insert(0,str(control/'v3'/'base'))
import nested as N
from surface import build
from ring import fit,infer
import torch,laspy,numpy as np

def fingerprint(values):
    h=hashlib.sha256()
    for k,v in sorted(values.items()):
        a=np.asarray(v)
        h.update(json.dumps([k,str(a.dtype),a.shape]).encode())
        h.update(a.tobytes())
    return h.hexdigest()

def features(files):
    result={}
    with zipfile.ZipFile(inp) as z:
        for j,k in enumerate(sorted(files),1):
            p=laspy.read(io.BytesIO(z.read(files[k])),laz_backend=laspy.LazBackend.Lazrs).xyz
            result[k]=build(p,N.source(k)=='NO')
            del p
            if j%30==0 or j==len(files):print('features',j,len(files),round(time.monotonic()-tic,1))
    return result

assert __debug__ and platform.python_version()=='3.12.3' and platform.machine()=='x86_64'
tic=time.monotonic()
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
ref=N.check_sources()
assert N.sha(inp)==ref['input_sha256']
deps={k:version(k) for k in ref['dependencies']}
assert deps==ref['dependencies']
assert N.sha(epochs)=='a062409420994cffcb3bef8c94b3ff482ad111c0d941ad83f45334bb73b63e5a'
schedule={int(k):int(median(v)) for k,v in json.loads(epochs.read_text())['cylinder'].items()}
assert schedule=={5027:6,6027:11,7027:10,8027:9}
out.mkdir()
(out/'pred').mkdir()
with zipfile.ZipFile(inp) as z:
    D={}
    for row in csv.DictReader(io.StringIO(z.read(N.geometry.TRAIN+'branch_references.csv').decode('utf-8-sig'))):
        D.setdefault(row['TreeID'],[]).append(float(row['Z']))
    for a in D.values():a.sort()
assert len(D)==189 and set(D)==set(N.manifest['groups'])
X=features({k:N.geometry.TRAIN+'laz/'+k+'.laz' for k in D})
receipt=dict(dataset=N.sha(inp),epochs=schedule,versions=deps,training=fingerprint(X),models={},predictions={})
models={}
for seed,n in sorted(schedule.items()):
    net=fit(seed,n,X,D)
    models[seed]=net
    receipt['models'][seed]=fingerprint({k:t.detach().numpy() for k,t in net.state_dict().items()})
    print('fitted',seed,n,round(time.monotonic()-tic,1))
del X
with zipfile.ZipFile(inp) as z:
    files={Path(n).stem:n for n in z.namelist() if '/test/laz/' in n and n.endswith('.laz')}
assert len(files)==64 and set(files).isdisjoint(D)
Q=features(files)
receipt['queries']=fingerprint(Q)
for seed,net in models.items():
    p=infer(net,Q)
    assert set(p)==set(files)
    for k,a in p.items():
        assert a.shape==(Q[k].shape[1],) and np.isfinite(a).all() and a.min()>=0 and a.max()<=1
    with (out/'pred'/f's{seed}.npz').open('xb') as fp:np.savez_compressed(fp,**p)
    receipt['predictions'][seed]=fingerprint(p)
N.write(out/'receipt.json',receipt)
print('done',N.sha(out/'receipt.json'),round(time.monotonic()-tic,1))
