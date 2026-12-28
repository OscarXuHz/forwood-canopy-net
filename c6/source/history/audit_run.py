"""Recompute file contents directly from saved arrays, in a process separate from assembly."""
import io,sys,math,json,csv,hashlib,zipfile,os
from pathlib import Path
import numpy as np
import decoder
from metrics import source
ROOT=Path(__file__).resolve().parent
def parse(path):
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None and not z.comment
        assert z.namelist()==['branch_references.csv','stem_references.csv']
        data=[]
        for i,f in enumerate(z.infolist()):
            assert f.compress_type==8 and not f.extra and not f.comment and not f.flag_bits&1
            b=z.read(f);assert b.endswith(b'\n') and b'\r' not in b
            a=b.splitlines(keepends=True)
            assert a[0]==[b'TreeID,Z,whorl_number\n',b'TreeID,Z,D\n'][i]
            d={}
            for r in a[1:]:
                k,h,v=r.decode().strip().split(',')
                seq=d.setdefault(k,[])
                assert float(h)>=0 and math.isfinite(float(h)) and (not seq or float(h)>seq[-1][0])
                assert f'{float(h):.6f}'==h
                if i:assert f'{float(v):.7f}'==v and 0<=float(v)<2
                else:assert int(v)==len(seq)+1
                seq.append((float(h),float(v),r))
            assert len(d)==64 and b''.join(v[2] for t in sorted(d) for v in d[t])==b[len(a[0]):]
            data.append(d)
    return data
def jdecode(p):
    score=[0.];seq=[[]]
    for i,gain in enumerate(p-p.sum()/(len(p)+p.sum())):
        prev=max(i-10,0)
        if gain+score[prev]>score[-1]+1.e-12:
            seq.append(seq[prev]+[i/100]);score.append(gain+score[prev])
        else:score.append(score[-1]);seq.append(seq[-1])
    return seq[-1] or [int(np.argmax(p))/100]
def read(d,label,k,key):
    with np.load(d/label/(k+'.npz'),allow_pickle=False) as f:return f[key]
def audit(old,d):
    p=json.loads((ROOT/'actual.json').read_text())
    m=json.loads((d/'manifest.json').read_text())
    ids=m['trees'];assert len(ids)==64
    a=parse(old);b=parse(d/'canopy_fusion_C4.zip')
    filename=d/('canopy_fusion_'+p['name']+'.zip')
    if p['name']=='C4':assert not (d/'canopy_fusion_C5.zip').exists()
    c=parse(filename)
    assert all(t.keys()==ids.keys() for t in a+b+c)
    for k,info in ids.items():
        s=source(k)
        original=[v[0] for v in a[0][k]]
        if s=='NO':
            j=read(d,'J',k,'p')
            assert jdecode(j)==original
            q0=np.zeros(info['n']);q0[:len(j)]=j
            resolve=jdecode
        else:
            q0=(read(d,'LP',k,'L').astype(float)+read(d,'LP',k,'P').astype(float))/2
            if s=='FI':q0=(3*q0+read(d,'Whorl1',k,'p').astype(float))/4
            def resolve(v):return decoder.decode(v,p['deploy'][s])
            assert resolve(q0)==[v[0] for v in b[0][k]]
        if s!='FI':assert a[0][k]==b[0][k]
        assert a[1][k]==b[1][k]
        names=['Point','Field'] if s!='NO' else ['Norway']
        active=[n for n in names if p['changes'][s] and s in p['inputs'][n]['sources']]
        assert active==info['components']
        divisor=8 if s!='NO' else 4
        mix=(divisor-len(active))*q0
        for n in active:mix+=read(d,n,k,'p').astype(float)
        mix/=divisor
        if not p['changes'][s]:assert b[0][k]==c[0][k]
        else:assert resolve(mix)==[v[0] for v in c[0][k]]
        with np.load(d/'predictions'/(k+'.npz'),allow_pickle=False) as ar:
            assert np.array_equal(ar['p'],mix) and np.array_equal(ar['c4'],q0)
            assert ar['branch'].tolist()==[v[0] for v in c[0][k]]
            assert ar['c4_points'].tolist()==[v[0] for v in b[0][k]]
            stem=ar['stem']
        assert [t[0] for t in b[1][k]]==[t[0] for t in c[1][k]]
        if not p['changes']['stem']:assert b[1][k]==c[1][k]
        extra={}
        for label in ['Upper','Target']:
            if p['changes']['stem'] and s in p['inputs'][label]['sources']:
                extra[label]=read(d,label,k,'profile')
        for ii,((h,v,raw),(_,u,line)) in enumerate(zip(b[1][k],c[1][k],strict=True)):
            vals=[]
            for label in ['Upper','Target']:
                t=extra.get(label)
                if t is None or label=='Upper' and (s!='FI' or h<15) or not t[0,0]<=h<=t[-1,0]:vals.append(v)
                else:vals.append(float(np.interp(h,t[:,0],t[:,1])))
            ans=.8*v+.1*vals[0]+.1*vals[1] if vals!=[v,v] else v
            assert abs(stem[ii,1]-ans)<1.e-12 and stem[ii,0]==h
            assert f'{stem[ii,1]:.7f}'==f'{u:.7f}'
            if vals==[v,v]:assert raw==line
    fp=hashlib.sha256(filename.read_bytes()).hexdigest()
    assert fp==m['actual']['sha256']
    print('Independent row and component checks passed',len(ids),p['name'],fp)
if __name__=='__main__':audit(Path(sys.argv[1]),Path(sys.argv[2]))
