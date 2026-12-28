import os,sys,zipfile,hashlib,json,shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
HERE=Path(__file__).resolve().parent
ZIP=Path(os.environ['DATASET'])
BASE='ST_WhorlDetection_StemEstimation/train/'
TEST=BASE.replace('/train/','/test/')
def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):return json.loads(Path(path).read_text())
def dump(path,x):
    with open(path,'x') as f:json.dump(x,f,indent=1,sort_keys=True,allow_nan=False)
assert __debug__ and sha(HERE/'folds.json')=='b6e2355d6dda7187c5c93860701f532b5b6bf388e0ca830f56563e5af9e749b8'
folds=read(HERE/'folds.json')
IDS=sorted(folds['groups'])
def ids_from_zip():
    with zipfile.ZipFile(ZIP) as z:
        keys=sorted(Path(p).stem for p in z.namelist() if p.startswith(TEST+'laz/') and p.endswith('.laz'))
    assert len(keys)==len(set(keys))==64 and set(keys).isdisjoint(IDS)
    return keys
def guard():
    if Path('STOP').exists():return 'stop'
    if shutil.disk_usage('.').free<=float(os.getenv('RESERVE_GIB','4'))*2**30:return 'disk'
    if os.getenv('MIN_MEMORY_GIB'):
        if int(next(v for v in open('/proc/meminfo') if v.startswith('MemAvailable:')).split()[1])<=float(os.environ['MIN_MEMORY_GIB'])*2**20:return 'memory'
    return ''
def batch(fn,keys):
    assert not guard()
    jobs=min(len(os.sched_getaffinity(0)),4)
    with ProcessPoolExecutor(jobs,mp_context=get_context('fork')) as p:
        for i,v in enumerate(p.map(fn,keys)):
            if i%20==0 or i+1==len(keys):print(fn.__name__,i+1,len(keys),v,flush=True)
            assert not guard()
def fingerprint(d):
    h=hashlib.sha256()
    for k in sorted(d):
        x=np.asarray(d[k]);h.update(str((k,x.shape,x.dtype.str)).encode());h.update(x.tobytes())
    return h.hexdigest()
