"""Independent verification. Uses only the archive, scan metadata and frozen arrays."""
import csv,hashlib,io,json,math,re,sys,zipfile
from pathlib import Path
import numpy as np
import laspy

def source(k):
    return 'NO' if k.startswith('plot') else ('FI' if k.isdigit() else 'SE')
def sha(raw):return hashlib.sha256(raw).hexdigest()
def checkzip(p):
    with zipfile.ZipFile(p) as f:
        assert f.namelist()==['branch_references.csv','stem_references.csv'] and not f.comment
        assert f.testzip() is None
        assert all(not a.extra and not a.comment and a.compress_type==8 and not a.flag_bits&1 for a in f.infolist())
        rows=[f.read(n) for n in f.namelist()]
    assert all(q.endswith(b'\n') and b'\r' not in q for q in rows)
    assert rows[0].startswith(b'TreeID,Z,whorl_number\n') and rows[1].startswith(b'TreeID,Z,D\n')
    out=[]
    for i,data in enumerate(rows):
        d={}
        for line in data.splitlines(keepends=True)[1:]:
            key,z,val=line.decode().rstrip('\n').split(',')
            assert re.fullmatch('[0-9]+[.][0-9]{6}',z)
            if i:assert re.fullmatch('[0-9]+[.][0-9]{7}',val) and 0<=float(val)<2.
            u=d.setdefault(key,[])
            assert 0<=float(z)<100 and (not u or float(z)>u[-1][0])
            if not i:assert str(len(u)+1)==val
            u.append((float(z),float(val),line))
        assert len(d)==64 and list(d)==sorted(d)
        assert b''.join(a[2] for t in d.values() for a in t)==data.split(b'\n',1)[1]
        out.append(d)
    return out
def peaks(p):
    half=np.arange(-12,13)/3.
    kernel=np.exp(-.5*half**2)
    v=np.convolve(np.pad(p,12,mode='symmetric'),kernel/kernel.sum(),mode='valid')
    ix=[i for i,x in enumerate(v) if x>=.30 and (not i or x>v[i-1]) and (i+1==len(v) or x>=v[i+1])]
    out=[]
    for i in sorted(ix,key=lambda x:-v[x]):
        if all(abs(i-j)>=8 for j in out):out.append(i)
    return sorted(i/100 for i in out)

def north(p):
    value=p-p.sum()/(len(p)+p.sum())
    optimum=[0.]
    result=[[]]
    for i,gain in enumerate(value):
        left=max(0,i-10)
        alt=gain+optimum[left]
        if alt>optimum[-1]+1.e-12:
            optimum.append(alt)
            result.append(result[left]+[i/100])
        else:
            optimum.append(optimum[-1])
            result.append(result[-1])
    return result[-1] or [int(np.argmax(p))/100]

def sweden(z,p,model):
    import expected
    pts,note,q=expected.decode(z,p,model,details=True)
    b,rate=expected.intensity(z,q)
    laws=expected.scenarios(b,rate,model['corr'],model['tops'],np.array(pts))
    # Integrate by enumerating shared phase intervals at the selected points.
    scores=[]
    for l,r,total in laws:
        edges=np.unique(np.r_[0.,1.,total%1,l%1,r%1])
        u=(edges[1:]+edges[:-1])*.5
        left=np.ceil(l[:,None]-u)
        hits=(left<np.ceil(r[:,None]-u)).sum(0)
        truth=np.ceil(total-u)
        count=(left<truth).sum(0)
        scores.append(np.sum((2*hits/(truth+count))*np.diff(edges)))
    assert len(scores)==21 and abs(np.mean(scores)-note['expected'])<1.e-10
    return pts

def verify(dataset,base):
    candidate=Path('canopy_fusion_C2.zip')
    br,st=checkzip(candidate)
    prev,old=checkzip(base)
    assert old==st and sorted(old)==sorted(br)==sorted(prev)
    with zipfile.ZipFile(base) as a, zipfile.ZipFile(candidate) as b:
        stem=b.read('stem_references.csv')
        assert stem==a.read('stem_references.csv')
        assert sha(stem)=='4f03b57ca17128b36877bd0a25b452ce7de786a1256a0411df60b8cb435bcff8'
        branch=sha(b.read('branch_references.csv'))
    rule=json.loads(Path(__file__).with_name('deploy.json').read_text())
    with zipfile.ZipFile(dataset) as d:
        names=[n for n in d.namelist() if n.startswith('ST_WhorlDetection_StemEstimation/test/laz/') and n.endswith('.laz')]
        assert sorted(Path(n).stem for n in names)==sorted(br)
        tops={}
        for n in names:
            with laspy.open(io.BytesIO(d.read(n))) as f:tops[Path(n).stem]=float(f.header.maxs[2])
    assert sorted(p.stem for p in Path('evidence').glob('*.npz'))==sorted(br)
    rows={};counts={};changed={};files={}
    for k in br:
        s=source(k)
        rows[s]=rows.get(s,0)+len(br[k])
        counts[s]=counts.get(s,0)+1
        changed[s]=changed.get(s,0)+int(br[k]!=prev[k])
        assert [x[0] for x in st[k]]==[.6,1.3,*range(2,math.ceil(max(2.,tops[k]))+3)]
        with np.load(Path('evidence')/(k+'.npz'),allow_pickle=False) as a:
            z,p=a['z'],a['p']
            assert z.shape==p.shape and abs(z[-1]-tops[k])<.010001
            assert np.max(abs(z-np.arange(len(z))/100))<1e-12 and np.all((p>=0)&(p<=1))
            if s=='NO':heights=north(p)
            else:
                rec='CD' if s=='FI' else 'BCD'
                assert rule[s]['a']['recipe']==rec
                for m in set(rec+'FGHN'):assert a[m].shape==(5,len(z)) and np.all((a[m]>=0)&(a[m]<=1))
                av=sum(a[m].mean(0).astype(float) for m in rec)/len(rec)
                lv=sum(a[m].astype(float).mean(0).astype('f').astype(float) for m in 'CDFGHN')/6
                q=(av+lv)/2
                assert np.array_equal(p,q)
                heights=peaks(q) if s=='FI' else sweden(z,q,rule['SE']['model'])
            assert [t[0] for t in br[k]]==heights and max(heights)<=tops[k]+.010001
            assert np.all(np.diff(heights)>={'FI':.08,'SE':.10,'NO':.11}[s]-1e-9)
        files.setdefault(s,hashlib.sha256()).update(b''.join(t[-1] for t in br[k]))
    assert counts==dict(FI=45,NO=7,SE=12)
    assert sum(map(len,st.values()))==1709
    report=dict(trees=counts,rows=rows,changed=changed,stem=sha(stem),branch=branch,
                by_source={k:v.hexdigest() for k,v in files.items()},sha256=sha(candidate.read_bytes()))
    with open('check.json','x') as f:json.dump(report,f,indent=1,sort_keys=True)
    print('verified',report)
if __name__=='__main__':
    assert __debug__
    verify(*map(Path,sys.argv[1:]))
