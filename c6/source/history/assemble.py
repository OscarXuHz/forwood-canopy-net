"""Construct both the retained C4 control and the selected output. No candidate changes here."""
from pathlib import Path
import os,sys,json,hashlib,math,io,zipfile
import laspy
import numpy as np
from anonymous import PREFIX,ids,scope,guard
from kernel import *
from portable import digest,read_zip,encode,compare
import decoder,method_j
ROOT=Path(__file__).resolve().parent
def arrays(out,name,k):
    with np.load(out/name/(k+'.npz'),allow_pickle=False) as f:return dict(f)
def main(prior,out):
    guard()
    plan=json.loads((ROOT/'actual.json').read_text())
    original=json.loads((ROOT/'prior/deploy.json').read_text())
    archive=Path(os.environ['DATASET'])
    keys=ids(archive)
    c3=read_zip(prior,keys)
    controls={};picked={};d0={};d1={};infos={};new=plan['changes']
    assert plan['name']==('C5' if any(new.values()) else 'C4')
    (out/'predictions').mkdir()
    with zipfile.ZipFile(archive) as pack:
        for k in keys:
            guard()
            raw=pack.read(PREFIX+k+'.laz')
            height=float(laspy.read(io.BytesIO(raw),laz_backend=laspy.LazBackend.Lazrs).xyz[:,2].max())
            s=source(k);n=int(math.ceil(100*height))+1
            ep=[z for z,_,_ in c3[0][k]]
            if s=='NO':
                a=arrays(out,'J',k)
                assert method_j.decode(a['p'])==ep and abs(float(a['maxZ'])-height)<1.e-8
                control=align_j(a['p'],n)
                pts=ep
                fn=method_j.decode
            else:
                lp=arrays(out,'LP',k)
                check_z(lp['z'],n)
                c=check_p(lp['q'],n)
                assert decoder.decode(c,original[s])==ep
                control=pair(c,arrays(out,'Whorl1',k)['p']) if s=='FI' else c
                def fn(v):return decoder.decode(v,plan['deploy'][s])
                pts=fn(control)
                if s=='SE':assert pts==ep
            m={name:arrays(out,name,k)['p'] for name in FAMILIES[s] if scope(name,s,plan)}
            q=fuse(control,m,s)
            result=fn(q) if new[s] else pts
            controls[k]=check_points(pts);picked[k]=check_points(result)
            d0[k]=[(z,d) for z,d,_ in c3[1][k]]
            def optional(label):return arrays(out,label,k)['profile'].tolist() if scope(label,s,plan) else None
            d1[k]=[(r['z'],r['C5_raw']) for r in stem_rows(s,d0[k],optional('Upper'),optional('Target'))]
            assert max(result)<=height+.01+1e-8 and max(pts)<=height+.01+1e-8
            with (out/'predictions'/(k+'.npz')).open('xb') as w:
                np.savez(w,source=s,c4=control,p=q,branch=result,c4_points=pts,stem=d1[k],base_stem=d0[k])
            infos[k]=dict(source=s,top=height,n=n,laz_sha256=hashlib.sha256(raw).hexdigest(),components=list(m))
    c4=out/'canopy_fusion_C4.zip'
    encode(controls,d0,c3,dict(FI=True,SE=False,NO=False,stem=False),c4)
    r0=compare(prior,c4,dict(FI=True,SE=False,NO=False,stem=False))
    result=c4
    if plan['name']=='C5':
        result=out/'canopy_fusion_C5.zip'
        encode(picked,d1,read_zip(c4),new,result)
    r=compare(c4,result,new)
    with open(out/'manifest.json','x') as f:json.dump(dict(C4=r0,actual=r,version=plan['name'],trees=infos),f,sort_keys=True,indent=1)
    print('verified',plan['name'],r,flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
