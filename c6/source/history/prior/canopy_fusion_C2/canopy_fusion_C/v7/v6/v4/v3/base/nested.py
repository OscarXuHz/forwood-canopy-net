"""Outer plots never supply targets to either the basis models or the weight fit."""
import csv,hashlib,io,json,math,resource,sys,time,zipfile
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here/'joint'))
from metrics import source,interpolate,grid
from predict import infer
from blind import estimate,geometry,refine
from geometry import profile
from cylinder import trace

def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check_sources():
    assert __debug__ and sha(here/'folds.json')=='b6e2355d6dda7187c5c93860701f532b5b6bf388e0ca830f56563e5af9e749b8'
    ref=json.loads((here/'original.json').read_text())
    for n,h in ref['source_sha256'].items():assert sha(here/'joint'/n)==h
    return ref
def write(p,obj):
    with open(p,'x') as f:json.dump(obj,f,indent=1,sort_keys=True,allow_nan=False)
manifest=json.loads((here/'folds.json').read_text())
def group(k):return manifest['groups'][k]
def no(keys):return sorted(k for k in keys if source(k)=='NO')
def separate(train,val):
    assert train and val and set(train).isdisjoint(val)
    assert set(map(group,train)).isdisjoint(map(group,val))
def split(keys,n):
    bins=[[] for _ in range(n)]
    groups=defaultdict(list)
    for k in sorted(keys):groups[group(k)].append(k)
    for g in sorted(groups,key=lambda x:(-len(groups[x]),x)):
        min(bins,key=len).extend(groups[g])
    return list(map(sorted,bins))
def blind_feature(z,k,part='train'):
    assert source(k)=='NO' and part in ('train','test')
    # Remap exactly one named point cloud. Neither estimator receives a CSV handle.
    expected=geometry.TRAIN+'laz/'+k+'.laz'
    def read(n):
        assert n==expected
        return z.read(expected.replace('/train/','/'+part+'/'))
    src=SimpleNamespace(read=read)
    m,h,sem=geometry.measure(src,k)
    m=np.column_stack([m,np.full(len(m),h),np.full(len(m),sem)])
    return estimate.features(k,refine.newtrack(k,src,m))
def blind(train,val,F,D):
    assert set(train)==set(D) and set(train).isdisjoint(val)
    targets={k:np.asarray(D[k]).T for k in train}
    pred={k:list(zip(estimate.GRID,u)) for k,u in estimate.predict(val,train,F,targets,True)}
    assert sorted(pred)==sorted(val)
    return pred
def fold_models(train,val,features,labels):
    separate(train,val)
    assert set(labels)==set(train)
    R,T,F=features
    a=infer(SimpleNamespace(stems=labels),R,T,train,val)
    b=blind(train,val,F,labels)
    return a,b
def rows(val,a,b,D):
    out=[]
    for k in sorted(val):
        for h in grid(D[k][-1][0]):
            truth=interpolate(D[k],h)
            if truth is None:continue
            p,q=interpolate(a[k],h),interpolate(b[k],h)
            assert p is not None and q is not None and math.isfinite(p+q)
            out.append((k,float(h),1000.*(p-truth),1000.*(q-truth)))
    assert set(val)==set(k for k,*_ in out)
    return out
def weight(train,inner,features,D):
    assert set(D)==set(train) and sorted(sum(inner,[]))==sorted(train)
    assert inner==split(train,4)
    pts=[];audit=[]
    for val in inner:
        sub=sorted(set(train)-set(val))
        targets={k:D[k] for k in sub}
        a,b=fold_models(sub,val,features,targets)
        scored=rows(val,a,b,D)
        pts.extend(scored)
        audit.append(dict(fit=sub,val=val,n=len(scored)))
    den=math.fsum((b-a)**2 for k,h,a,b in pts)
    num=math.fsum(-a*(b-a) for k,h,a,b in pts)
    w=max(0.,min(1.,num/den)) if den else 0.
    return dict(w=w,num=num,den=den,n=len(pts),inner=audit)
def test_fold(train,val,inner,features,D):
    # Only training targets flow past this function boundary.
    assert set(train)==set(D)
    separate(train,val)
    fit=weight(train,inner,features,D)
    return fit,fold_models(train,val,features,D)
def totals(pts,w):
    s={k:[0,0.,0.,0.] for k,h,a,b in pts}
    for k,h,a,b in pts:
        x=s[k];x[0]+=1;x[1]+=a*a;x[2]+=b*b;x[3]+=((1.-w)*a+w*b)**2
    return s
def rmse(d):
    n,*s=map(math.fsum,zip(*d.values()))
    return [int(n)]+[math.sqrt(v/n) for v in s]
def scores(folds,s=None):
    return rmse({k:x for f in folds for k,x in f['scores'].items() if not s or source(k)==s})
def validate(R,T,F,D):
    ids=sorted(D);nor=no(ids)
    assert ids==sorted(manifest['groups'])==sorted(sum(manifest['outer'],[]))
    assert sorted(F)==nor and len(nor)==33
    result={}
    for mode,valids in [('outer',manifest['outer']),('lopo',[[k for k in nor if group(k)==g] for g in sorted(set(map(group,nor)))])]:
        reports=[]
        for i,val in enumerate(valids):
            train=sorted(set(ids)-set(val));separate(train,val)
            tr,va=no(train),no(val)
            inner=[no(v) for v in manifest['inner'][i]] if mode=='outer' else split(tr,4)
            features=tuple({k:f[k] for k in nor} for f in (R,T,F))
            fit,(a,b)=test_fold(tr,va,inner,features,{k:D[k] for k in tr})
            bytree=totals(rows(va,a,b,D),fit['w'])
            rest=sorted(set(val)-set(va))
            if rest:
                other=[k for k in train if source(k)!='NO']
                p=infer(SimpleNamespace(stems={k:D[k] for k in other}),R,T,other,rest)
                bytree.update(totals(rows(rest,p,p,D),0.))
            reports.append(dict(fit=fit,valid=va,scores=bytree,metrics=rmse(bytree)))
        result[mode]=reports
        result[mode+'_total']=scores(reports)
        print(mode,result[mode+'_total'],flush=True)
    result['by_source']={s:scores(result['outer'],s) for s in ('FI','NO','SE')}
    assert abs(result['outer_total'][1]-10.397283355057225)<1e-7
    assert abs(result['lopo_total'][1]-14.991284664660869)<1e-7
    assert abs(result['lopo_total'][2]-11.369167596410765)<1e-6
    n,base,control,combo=result['outer_total']
    wins=sum(f['metrics'][3]<f['metrics'][1] for f in result['outer'])
    assert n==3638 and result['lopo_total'][0]==844
    result['pass']=bool(base-combo>=.05 and wins>=3)
    result['outer_wins']=wins
    result['deployment']=weight(nor,split(nor,4),(R,T,F),{k:D[k] for k in nor})
    return result
def train_data(z,cache=None):
    D=defaultdict(list);F={};R={};T={}
    raw=z.read(geometry.TRAIN+'stem_references.csv')
    assert hashlib.sha256(raw).hexdigest()=='7736748d16940ea26afe97c8be14ce6db69a4a4d36459f39fc2f8cba1d49e349'
    for r in csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))):
        if r['D'].strip():D[r['TreeID']].append((float(r['Z']),float(r['D'])))
    D={k:sorted(v) for k,v in D.items()}
    for k in no(D):F[k]=blind_feature(z,k)
    if cache:
        path=cache/'round3/net/train.npz'
        assert sha(path)==manifest['train_sha256']
        with np.load(path,allow_pickle=False) as f:
            for i,k in enumerate(f['ids'].tolist()):
                R[k]=tuple(f[str(i)+x] for x in ['stem','counts'])+(float(f[f'{i}H']),float(f[f'{i}q']))
                T[k]=np.load(cache/'round2/tracks'/(k+'.npy'),allow_pickle=False)
    else:
        import laspy
        for k in sorted(D):
            a=laspy.read(io.BytesIO(z.read(geometry.TRAIN+'laz/'+k+'.laz')),laz_backend=laspy.LazBackend.Lazrs).xyz
            a[:,:2]-=a[:,:2].mean(axis=0)
            R[k]=profile(a);T[k]=trace(a,R[k][2],source(k)=='NO')
            del a
    return R,T,F,D
if __name__=='__main__':
    start=time.monotonic()
    check_sources()
    path=Path(sys.argv[1])
    assert path.stat().st_size==959582634
    with zipfile.ZipFile(path) as z:
        result=validate(*train_data(z,Path(sys.argv[2]) if len(sys.argv)==3 else None))
    print(result['pass'],result['outer_wins'],result['by_source'],result['deployment']['w'])
    write('nested.json',result)
    print('elapsed',time.monotonic()-start,'RSS KiB',resource.getrusage(0).ru_maxrss)
