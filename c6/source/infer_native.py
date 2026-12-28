"""Frozen native M, with a verified C4 parent. No ID is passed to the predictor."""
from pathlib import Path
from collections import Counter
import sys,os,tempfile,hashlib,json,zipfile,shutil,resource
import numpy as np
from portable import read_zip,digest,encode,compare
from metrics import source
from predict import infer
ROOT=Path(__file__).resolve().parent
PREFIX='ST_WhorlDetection_StemEstimation/test/laz/'
PARENT='12d86f5aa276b2e68774b52d34c47e777fafc0d8b1cdbf73c8d840feec1f5a33'
def guard(d):
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and len(os.sched_getaffinity(0))==1
    assert not (d.parent/'STOP').exists()
    assert shutil.disk_usage(d).free>int(os.environ.get('RESERVE_GIB','1'))*2**30
    x=resource.getrusage(0)
    assert not x.ru_nswap and x.ru_maxrss<3400*1024
    assert len(list(Path('/proc/self/task').iterdir()))==1
    assert int(next(r for r in Path('/proc/self/status').read_text().splitlines() if r.startswith('VmSwap:')).split()[1])==0
def main(dataset,d,parent):
    guard(d)
    assert digest(parent)==PARENT
    raw=d/'arrays';raw.mkdir()
    branch={};details={};change=dict(FI=False,NO=True,SE=False,stem=False)
    with zipfile.ZipFile(dataset) as z:
        names=sorted(s for s in z.namelist() if s.startswith(PREFIX) and s.endswith('.laz'))
        keys=[Path(s).stem for s in names]
        assert len(keys)==len(set(keys))==64 and Counter(map(source,keys))==dict(FI=45,NO=7,SE=12)
        assert all(s==PREFIX+t+'.laz' for s,t in zip(names,keys))
        old=read_zip(parent,keys)
        for t,name in zip(keys,names):
            s=source(t)
            branch[t]=[a for a,_,_ in old[0][t]]
            details[t]={'source':s,'version':'C4'}
            if s!='NO':continue
            guard(d)
            payload=z.read(name)
            with tempfile.NamedTemporaryFile(suffix='.laz',dir=d/'tmp') as f:
                f.write(payload);f.flush()
                v=infer(f.name,ROOT/'model')
            assert all(np.isfinite(a).all() for a in v.values())
            pts=v['points'];grid=v['z']
            assert len(pts)>0 and np.isin(pts,grid).all() and np.array_equal(grid,np.arange(len(grid))/100)
            assert all(len(v[key])==len(grid) and np.all((v[key]>=0)&(v[key]<=1)) for key in ('B','p','q_B'))
            assert np.all(np.diff(pts)>=.11-1.e-10)
            with (raw/(t+'.npz')).open('xb') as fp:np.savez(fp,**v)
            branch[t]=pts.tolist()
            details[t]=dict(source=s,version='M',count=len(pts),n=len(grid),sha256=hashlib.sha256(payload).hexdigest())
            print('Completed native M tree',sum(v['version']=='M' for v in details.values()),'of 7',flush=True)
    dst=d/'canopy_fusion_C6.zip'
    encode(branch,{t:[] for t in keys},old,change,dst)
    info=compare(parent,dst,change)
    with (d/'manifest.json').open('x') as fp:json.dump(dict(parent=PARENT,trees=details,actual=info),fp,indent=1,sort_keys=True,allow_nan=False)
    guard(d)
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
