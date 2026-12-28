"""Separate integrity, alignment, assignment and phase integration checks."""
from pathlib import Path
import sys,json,zipfile,io,math
import numpy as np,laspy
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'canopy_fusion_C2'))
from verify import source,checkzip,sweden,sha
base,dataset=map(Path,sys.argv[1:])
candidate=Path('canopy_fusion_C3.zip')
prior,prev=checkzip(base)
branch,stem=checkzip(candidate)
assert sorted(prior)==sorted(branch)==sorted(stem) and stem==prev
rule=json.loads((root/'deploy.json').read_text())
with zipfile.ZipFile(candidate) as a,zipfile.ZipFile(base) as b:
    st=a.read('stem_references.csv')
    assert st==b.read('stem_references.csv') and sha(st)=='4f03b57ca17128b36877bd0a25b452ce7de786a1256a0411df60b8cb435bcff8'
    def keep(q):return b''.join(r for r in q.read('branch_references.csv').splitlines(keepends=True) if r.startswith(b'plot'))
    assert keep(a)==keep(b) and sha(keep(a))=='83e5b34cd35a39057abc097bed595c0c87914ace66239776326f774ff85c461f'
    brhash=sha(a.read('branch_references.csv'))
with zipfile.ZipFile(dataset) as d:
    names=[n for n in d.namelist() if n.startswith('ST_WhorlDetection_StemEstimation/test/laz/') and n.endswith('.laz')]
    assert sorted(Path(n).stem for n in names)==sorted(branch)
    tops={}
    for n in names:
        with laspy.open(io.BytesIO(d.read(n))) as f:tops[Path(n).stem]=float(f.header.maxs[2])
assert sorted(x.stem for x in Path('evidence').glob('*.npz'))==sorted(k for k in branch if source(k)!='NO')
counts={};rows={};changed={};parts={}
for k in branch:
    s=source(k)
    counts[s]=counts.get(s,0)+1
    rows[s]=rows.get(s,0)+len(branch[k])
    changed[s]=changed.get(s,0)+int(prior[k]!=branch[k])
    parts[s]=parts.get(s,b'')+b''.join(t[2] for t in branch[k])
    assert [x[0] for x in stem[k]]==[.6,1.3,*range(2,math.ceil(max(2.,tops[k]))+3)]
    h=[t[0] for t in branch[k]]
    assert max(h)<=tops[k]+.010001
    if s=='NO':
        assert prior[k]==branch[k]
        continue
    with np.load(Path('evidence')/(k+'.npz'),allow_pickle=False) as a:
        z=np.arange(math.ceil(tops[k]*100)+1)/100.
        assert np.array_equal(a['z'],z)
        for m in 'CDFGHN':assert a[m].shape==(5,len(z)) and np.all((a[m]>=0)&(a[m]<=1))
        assert a['p'].shape==z.shape and np.all((a['p']>=0)&(a['p']<=1))
        l=sum(a[m].astype('f8').mean(0).astype('f').astype('f8') for m in 'CDFGHN')/6
        q=(l+a['p'])/2
        assert np.array_equal(l,a['l']) and np.array_equal(q,a['q'])
        assert rule[s]['model']['source']==s and np.all(np.diff(h)>=.1-1e-9)
        # The predecessor's phase verifier accepts either non-Norwegian source.
        assert sweden(z,q,rule[s]['model'])==h
assert counts==dict(FI=45,SE=12,NO=7) and changed['NO']==0 and sum(map(len,stem.values()))==1709
report=dict(trees=counts,rows=rows,changed=changed,stem=sha(st),branch=brhash,
            by_source={k:sha(v) for k,v in parts.items()},sha256=sha(candidate.read_bytes()))
with open('check.json','x') as f:json.dump(report,f,sort_keys=True,indent=1)
print('verified',report)
