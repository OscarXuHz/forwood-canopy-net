"""Compare independent run artifacts, including the exact bytes of every saved array."""
import collections,hashlib,json,sys,zipfile
from pathlib import Path
import numpy as np
def hashfile(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(a,b):
    assert a.resolve()!=b.resolve()
    assert (a/'REPLICA.sha256').read_bytes()==(b/'REPLICA.sha256').read_bytes()
    items=[row.split('  ',1) for row in (a/'REPLICA.sha256').read_text().splitlines()]
    assert len(set(k for _,k in items))==len(items)
    summary=collections.defaultdict(lambda:{'files':0,'arrays':0,'values':0})
    for h,name in items:
        f=Path(name);assert not f.is_absolute() and '..' not in f.parts
        s=summary[f.parts[0]]
        s['files']+=1
        assert h==hashfile(a/f)==hashfile(b/f),name
        if f.suffix=='.npz':
            with np.load(a/f,allow_pickle=False) as u,np.load(b/f,allow_pickle=False) as v:
                assert u.files==v.files
                for k in u.files:
                    x,y=u[k],v[k]
                    assert x.shape==y.shape and x.dtype==y.dtype and x.tobytes()==y.tobytes(),(name,k)
                    s['arrays']+=1;s['values']+=int(x.size)
        if f.suffix=='.npy':
            x,y=[np.load(p/f,mmap_mode='r',allow_pickle=False) for p in (a,b)]
            assert x.dtype==y.dtype and x.shape==y.shape and np.array_equal(x,y)
            s['arrays']+=1;s['values']+=int(x.size)
    with zipfile.ZipFile(a/'canopy_fusion_C8.zip') as z,zipfile.ZipFile(b/'canopy_fusion_C8.zip') as r:
        assert z.namelist()==r.namelist() and len(z.namelist())==2
        for n in z.namelist():assert z.read(n)==r.read(n)
    assert len(json.loads((a/'audit/verified.json').read_text())['trees'])==64
    return dict(digest=hashfile(a/'canopy_fusion_C8.zip'),manifest=hashfile(a/'REPLICA.sha256'),
        breakdown=summary,**{key:sum(v[key] for v in summary.values()) for key in ('files','arrays','values')})
if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3
    print(json.dumps(check(Path(sys.argv[1]),Path(sys.argv[2])),indent=1,sort_keys=True))
