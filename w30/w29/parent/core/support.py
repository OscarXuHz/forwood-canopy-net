"""Shared, local-only helpers. Input is the original v2 competition ZIP."""
from pathlib import Path
import os,sys,resource,shutil,json,hashlib,csv,zipfile,io,math,multiprocessing
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import numpy as np
SRC=Path(__file__).resolve().parent
ZIP=Path(os.environ['DATASET'])
BASE='ST_WhorlDetection_StemEstimation/train/'
TEST=BASE.replace('/train/','/test/')
DATA_HASH='e31b324172cc3125f0456c6a0668b00b2cf1681112a5a0c62cb9dd5292b2f461'
PARENT='a70b1bee47ab035d83b159b93be0251071c3d1ff4809ff8fb7cbed650fea31ff'
SEEDS=(122824,122825,122826)
def read(path):return json.loads(Path(path).read_text())
def save(path,obj):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f:json.dump(obj,f,sort_keys=True,allow_nan=False,indent=1)
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def fingerprint(keys):
    return sha(json.dumps(sorted(keys),separators=(',',':')).encode())
def load(p):
    with np.load(p,allow_pickle=False) as x:return dict(x)
def store(filename,/,**data):
    a=Path(filename);a.parent.mkdir(exist_ok=True,parents=True)
    assert all(np.asarray(v).dtype.kind in 'fibu' and np.isfinite(v).all() for v in data.values())
    with a.open('xb') as f:np.savez(f,**data)
def source(t):
    return 'FI' if t.isdigit() else 'NO' if t.startswith('plot') else 'SE'
def plot(t):
    return source(t)+'-'+(t[0] if t.isdigit() else t.split('_')[0])
def roster(part):
    pre=part+'laz/'
    with zipfile.ZipFile(ZIP) as z:
        names=sorted(n for n in z.namelist() if n.startswith(pre) and n.endswith('.laz'))
    keys=[Path(n).stem for n in names]
    assert [pre+k+'.laz' for k in keys]==names and len(set(keys))==len(names)
    return keys
IDS=roster(BASE)
QUERY=roster(TEST)
assert not set(IDS)&set(QUERY)
assert [[sum(source(t)==s for t in v) for s in ['FI','NO','SE']] for v in (IDS,QUERY)]==[[131,33,25],[45,7,12]]
FOLDS=read(SRC/'plots.json')
assert set(FOLDS)=={plot(t) for t in IDS}
def fold(t):return FOLDS[plot(t)]
def subset(countries,hold=-1):
    return [t for t in IDS if source(t) in countries and fold(t)!=hold]
def held(countries,hold):
    return [t for t in IDS if source(t) in countries and fold(t)==hold]
def member(t,part):
    assert (part==TEST)==(os.environ.get('C8_PHASE')=='blind'),part
    if part==TEST:assert Path('TRAINED.sha256').is_file()

    assert t in (IDS if part==BASE else QUERY) and part in (BASE,TEST)
    with zipfile.ZipFile(ZIP) as z:return z.read(part+'laz/'+t+'.laz')
def refs_for(trees):
    assert os.environ.get('C8_PHASE')=='fit'
    values={t:[] for t in sorted(trees)}
    assert set(values)<=set(IDS)
    with zipfile.ZipFile(ZIP) as z:b=z.read(BASE+'branch_references.csv')
    assert sha(b)=='557d08eec0213e562e4eef4790f58e4f6fbb28ae58ebff50fddfee5c8ceabeee'
    for row in csv.DictReader(io.StringIO(b.decode('utf-8-sig'))):
        t=row['TreeID']
        if t in values:values[t].append(float(row['Z']))
    assert all(v and np.isfinite(v).all() for v in values.values())
    return {t:sorted(v) for t,v in values.items()}
def guard():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
    if Path('STOP').exists() or Path('../STOP').exists():raise RuntimeError('stop')
    if 'PACK_CORES' in os.environ:
        assert sorted(os.sched_getaffinity(0))==list(map(int,os.environ['PACK_CORES'].split(',')))
        assert os.getpriority(os.PRIO_PROCESS,0)==8
    free=shutil.disk_usage('.').free/2**30
    avail=int(next(l.split()[1] for l in open('/proc/meminfo') if l.startswith('MemAvailable:')))/2**20
    swap=int(next(l.split()[1] for l in open('/proc/self/status') if l.startswith('VmSwap:')))
    if free<float(os.environ.get('RESERVE_GIB',4)) or avail<float(os.environ.get('MIN_MEMORY_GIB',4)) or swap:
        raise RuntimeError(('resource limit',free,avail,swap))
def worker_limit():
    resource.setrlimit(resource.RLIMIT_AS,(3584*2**20,3584*2**20));guard()
def batch(fn,items):
    guard()
    items=list(items)
    limit=resource.getrlimit(resource.RLIMIT_AS)
    resource.setrlimit(resource.RLIMIT_AS,(1536*2**20,limit[1]))
    try:
        with ProcessPoolExecutor(max_workers=min(4,len(os.sched_getaffinity(0)),len(items)),
                mp_context=multiprocessing.get_context('fork'),initializer=worker_limit) as p:
            out=[]
            for i,val in enumerate(p.map(fn,items),1):
                out.append(val)
                if i==1 or i%20==0 or i==len(items):
                    print(fn.__name__,i,'/',len(items),flush=True);guard()
        return out
    finally:resource.setrlimit(resource.RLIMIT_AS,limit)
if __name__=='__main__':
    guard()
    assert digest(ZIP)==DATA_HASH
    print('Verified v2 and group roster',len(IDS),len(QUERY),len(FOLDS),flush=True)
