"""Independently check direct CSV rows and native decision using the archived signal arrays."""
import sys,io,json,zipfile,hashlib,re
from pathlib import Path
from collections import defaultdict
import numpy as np
import decision
from metrics import source
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def parse(q):
    result={}
    with zipfile.ZipFile(q) as z:
        assert z.testzip() is None and not z.comment
        assert z.namelist()==['branch_references.csv','stem_references.csv']
        for idx,m in enumerate(z.infolist()):
            assert m.compress_type==8 and not m.extra and not m.comment and not m.flag_bits&1
            b=z.read(m);lines=b.splitlines(keepends=True)
            assert lines[0]==[b'TreeID,Z,whorl_number\n',b'TreeID,Z,D\n'][idx]
            result[idx]=defaultdict(list)
            for item in lines[1:]:
                t,v,w=item.decode('ascii').strip().split(',')
                rows=result[idx][t];z0=float(v)
                assert 0<=z0<100 and v==f'{z0:.6f}' and (not rows or z0>rows[-1][0])
                if idx:assert 0<=float(w)<2 and w==f'{float(w):.7f}'
                else:assert w==str(1+len(rows))
                rows.append((z0,item))
            assert len(result[idx])==64 and b==lines[0]+b''.join(r[1] for k in sorted(result[idx]) for r in result[idx][k])
            result[idx+2]=hashlib.sha256(b).hexdigest()
    return result
def check(d,parent):
    a=parse(parent);file=d/'canopy_fusion_C6.zip';b=parse(file)
    m=json.loads((d/'manifest.json').read_bytes())
    assert sha(file)==m['actual']['sha256'] and sha(parent)==m['parent']
    assert a[3]==b[3] and a[1]==b[1]
    assert a[0].keys()==a[1].keys()==b[0].keys()==m['trees'].keys()
    model=json.loads((ROOT/'model/calibration.json').read_bytes())
    counts={}
    for s,n in [('FI',45),('NO',7),('SE',12)]:
        k=[q for q in a[0] if source(q)==s]
        assert len(k)==n
        counts[s]=dict(trees=n,old=sum(len(a[0][t]) for t in k),new=sum(len(b[0][t]) for t in k),different=sum(a[0][t]!=b[0][t] for t in k))
        for t in k:
            assert m['trees'][t]['source']==s
            if s!='NO':
                assert a[0][t]==b[0][t] and m['trees'][t]['version']=='C4'
                continue
            assert m['trees'][t]['version']=='M'
            with np.load(d/'arrays'/(t+'.npz'),allow_pickle=False) as z:
                th=np.array([z['drop'+str(i)] for i in range(122716,122719)])
                e=.75*((z['J']+z['tight']+z['wide'])/3)+.25*th.mean(0)
                n0=np.mean([z['net'+str(i)] for i in range(122719,122722)],axis=0)
                assert np.array_equal(.5*(e+n0),z['B'])
                re,pt,note=decision.decide(dict(z),model,False)
                for key in ('p','q_B','points'):assert np.array_equal(re[key],z[key])
                assert note['M']['expected_R_M']>=note['M']['target']-1.e-12
                assert pt['M']==[v for v,_ in b[0][t]]
                assert len(z['z'])==m['trees'][t]['n']
    out=dict(checks=counts,stem_sha256=b[3],stem_rows=sum(map(len,b[1].values())),branch_sha256=b[2],branch_rows=sum(map(len,b[0].values())),sha256=sha(file),trees=64)
    with (d/'check.json').open('x') as f:json.dump(out,f,indent=1,sort_keys=True)
    print(out)
if __name__=='__main__':check(*map(Path,sys.argv[1:]))
