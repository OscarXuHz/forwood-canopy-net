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

def indep_peaks(old,a):
    p=np.copy(old)
    n=min(len(p),len(a)-1)
    p[:n]=(p[:n]+(a[:n]+a[1:n+1])/2)/2
    g=np.exp(-.5*(np.arange(-5,6)/1.5)**2)
    smooth=np.correlate(np.pad(p,5,mode='edge'),g/g.sum(),'valid')
    ids=np.flatnonzero((smooth[1:-1]>=.35)&(smooth[1:-1]>=smooth[:-2])&(smooth[1:-1]>smooth[2:]))+1
    z=[]
    for j in ids[np.argsort(-smooth[ids],kind='stable')]:
        left,centre,right=smooth[j-1:j+2]
        curv=left+right-2*centre
        adjust=np.clip((left-right)/(2*curv),-.5,.5) if curv< -1e-12 else 0.
        height=(j+.5+adjust)/100
        if height>=.4 and all(abs(h-height)>=.16 for h in z):z.append(height)
    if not z:z=[(40.5+np.argmax(smooth[40:]))/100]
    return [float(f'{h:.6f}') for h in sorted(z)]

def run(dataset,legacy,probs,root,dest):
    old,old_st=checkzip(legacy)
    candidate=dest/'canopy_fusion_C.zip'
    br,st=checkzip(candidate)
    assert sorted(old)==sorted(br)==sorted(st)==sorted(old_st)
    kept={};tops={}
    with zipfile.ZipFile(dataset) as d:
        files={Path(n).stem:n for n in d.namelist() if '/test/laz/' in n and n.endswith('.laz')}
        assert sorted(files)==sorted(br)
        for k,n in files.items():
            with laspy.open(io.BytesIO(d.read(n))) as f:tops[k]=float(f.header.maxs[2])
    total=0;nf=0;changed=0;by={}
    with np.load(probs,allow_pickle=False) as prior:
        for k in sorted(st):
            s=source(k);by[s]=by.get(s,0)+len(br[k])
            if s=='FI':
                with np.load(root/'whorl'/'pred'/(k+'.npz'),allow_pickle=False) as w:
                    assert np.allclose(w['z'],np.arange(len(w['p']))/100,rtol=0,atol=1e-13)
                    assert indep_peaks(prior[k],w['p'])==[h for h,d,l in br[k]]
                nf+=1
            else:
                assert old[k]==br[k]
                kept[s]=kept.get(s,b'')+b''.join(t[-1] for t in br[k])
            hs=[t[0] for t in st[k]]
            assert hs==[t[0] for t in old_st[k]]==[.6,1.3,*range(2,math.ceil(max(2.,tops[k]))+3)]
            with np.load(root/'stem'/'pred'/(k+'.npz'),allow_pickle=False) as v:
                assert hs[-1]<=v['z'][-1]
                incoming=np.interp(hs,v['z'],v['p'])
            for (h,d,line),(a,b,_),q in zip(st[k],old_st[k],incoming,strict=True):
                assert abs(d-(4*b+q)/5)<5.00001e-8
                changed+=int(b!=d);total+=1
    assert nf==45 and total==1709 and changed>0 and len(kept)==2
    report=dict(trees=len(br),stem=total,branch=sum(by.values()),rows=by,fi_verified=nf,
                changed_cells=changed,unchanged={s:sha(x) for s,x in kept.items()},
                sha256=sha(candidate.read_bytes()))
    with (dest/'check.json').open('x') as fp:json.dump(report,fp,indent=1,sort_keys=True)
    print('independent verification',report)
if __name__=='__main__':
    assert __debug__
    run(*(Path(a) for a in sys.argv[1:]))
