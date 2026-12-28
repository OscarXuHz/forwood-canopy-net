"""Bit-level and per-array comparison of independent empty-directory runs."""
import sys,hashlib,json
from pathlib import Path
import numpy as np
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pair(a,b):
    assert a.resolve()!=b.resolve()
    meta=json.loads((a/'manifest.json').read_bytes())
    files=['manifest.json','canopy_fusion_C4.zip']
    if meta['version']=='C5':files+=['canopy_fusion_C5.zip']
    for name in files:assert (a/name).read_bytes()==(b/name).read_bytes()
    def indices(path):
        return sorted(p.relative_to(path) for p in path.rglob('*.npz') if p.relative_to(path).parts[0] not in ('work','tmp','upstream'))
    paths=indices(a)
    assert indices(b)==paths and sum(p.parts[0]=='predictions' for p in paths)==64
    n=0
    for q in paths:
        with np.load(a/q,allow_pickle=False) as x,np.load(b/q,allow_pickle=False) as y:
            assert x.files==y.files
            for k in x.files:
                assert x[k].dtype==y[k].dtype and np.array_equal(x[k],y[k]) and x[k].tobytes()==y[k].tobytes(),(q,k)
                n+=1
    hashes={q:sha(a/q) for q in files}
    return dict(files=hashes,array_sets=len(paths),values_checked=sum(v['n'] for v in meta['trees'].values()),arrays=n,trees=64)
if __name__=='__main__':
    print(json.dumps(pair(Path(sys.argv[1]),Path(sys.argv[2])),indent=1))
