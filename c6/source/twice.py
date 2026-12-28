"""Require identical numeric arrays, file members and archive bytes across clean runs."""
import json,sys,hashlib,zipfile
from pathlib import Path
import numpy as np
def compare(a,b):
    assert a.resolve()!=b.resolve()
    names=['check.json','manifest.json','canopy_fusion_C6.zip']
    z=names[2]
    with zipfile.ZipFile(a/z) as x,zipfile.ZipFile(b/z) as y:
        assert x.namelist()==y.namelist()==['branch_references.csv','stem_references.csv']
        for p in x.namelist():assert x.read(p)==y.read(p)
    keys=[sorted(t.relative_to(q) for t in (q/'arrays').glob('*.npz')) for q in [a,b]]
    assert keys[0]==keys[1] and len(keys[0])==7
    results={};arrays=0;scalar=0
    for p in names+keys[0]:
        assert (a/p).read_bytes()==(b/p).read_bytes()
        results[str(p)]=hashlib.sha256((a/p).read_bytes()).hexdigest()
    for p in keys[0]:
        with np.load(a/p,allow_pickle=False) as x,np.load(b/p,allow_pickle=False) as y:
            assert x.files==y.files
            for k in x.files:
                u=x[k];v=y[k]
                assert u.dtype==v.dtype and u.shape==v.shape and np.array_equal(u,v) and u.tobytes()==v.tobytes()
                arrays+=1;scalar+=u.size
    return dict(check=json.loads((a/'check.json').read_bytes()),files=results,arrays=arrays,values=scalar)
if __name__=='__main__':print(json.dumps(compare(Path(sys.argv[1]),Path(sys.argv[2])),indent=1,sort_keys=True))
