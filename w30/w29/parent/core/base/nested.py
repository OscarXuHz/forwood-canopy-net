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


from support import plot as group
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
