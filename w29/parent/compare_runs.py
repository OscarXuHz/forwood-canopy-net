"""Read-only comparison of two completed M29 directories."""
import collections,sys,zipfile,json
from pathlib import Path
import numpy as np
from inventory import digest,inventory

def compare(a,b):
    assert a.resolve()!=b.resolve() and (a/'FILES.json').read_bytes()==(b/'FILES.json').read_bytes()
    inventory_a=json.loads((a/'FILES.json').read_bytes())
    assert inventory_a==inventory(a)==inventory(b)
    counts=collections.defaultdict(lambda:dict(files=0,bytes=0,arrays=0,values=0))
    for n,(sha,size) in inventory_a.items():
        left,right=a/n,b/n
        assert not left.samefile(right)
        with left.open('rb') as x,right.open('rb') as y:
            while True:
                u=x.read(2**20)
                assert u==y.read(2**20),n
                if not u:break
        key='/'.join(Path(n).parts[:2]) if n.startswith(('core/','members/','runtime/')) else Path(n).parts[0]
        tally=counts[key]
        tally['files']+=1
        tally['bytes']+=size
        def arrays(x,y):
            assert x.shape==y.shape and x.dtype==y.dtype and x.tobytes()==y.tobytes(),n
            tally['arrays']+=1
            tally['values']+=int(x.size)
        if n.endswith('.npz'):
            with np.load(left,allow_pickle=False) as x,np.load(right,allow_pickle=False) as y:
                assert x.files==y.files
                for field in x.files:arrays(x[field],y[field])
        if n.endswith('.npy'):arrays(np.load(left,allow_pickle=False),np.load(right,allow_pickle=False))
        if n.endswith('.zip'):
            with zipfile.ZipFile(left) as x,zipfile.ZipFile(right) as y:
                assert x.namelist()==y.namelist() and not x.testzip() and not y.testzip()
                for field in x.namelist():assert x.read(field)==y.read(field)
    totals={k:sum(v[k] for v in counts.values()) for k in ('files','arrays','values','bytes')}
    return dict(inventory=digest(a/'FILES.json'),candidate=digest(a/'canopy_fusion_M29.zip'),
                totals=totals,breakdown=counts,byte_comparison='identical',independent_files=True)
if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3
    print(json.dumps(compare(Path(sys.argv[1]),Path(sys.argv[2])),indent=1,sort_keys=True))
