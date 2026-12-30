"""Role-agnostic computations for the S10 extension to a freshly rebuilt parent.
No dataset handles, split loaders, score functions or release flags live here.
"""
from collections import Counter
from hashlib import sha256
import math,json
import numpy as np
import refit_s
import candidate_s as mix
import io_release as io
from refit_s import need

def digest(b):return sha256(b).hexdigest()
def identity(x):return digest(json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':')).encode())
def state(model):
    if type(model)==tuple:
        return ['tuple',[state(x) for x in model]]
    if type(model) in (int,float) or isinstance(model,np.floating):
        need(np.isfinite(model),'invalid coefficient')
        return ['scalar',float(model).hex()]
    need(isinstance(model,np.ndarray) and model.dtype.kind=='f' and np.isfinite(model).all(),'invalid coefficient array')
    return ['tensor',model.dtype.str,list(model.shape),digest(model.tobytes(order='C'))]
def check_cloud(x):
    need(isinstance(x,np.ndarray) and x.ndim==2 and x.shape[1]==3 and x.shape[0]>0 and
         x.dtype==np.float64 and x.flags.f_contiguous and np.isfinite(x).all(),'unexpected point layout')
    x.setflags(write=False)
    H=float(x[:,2].max())
    need(3.<H<120.,'height outside range')
    return H,digest(np.asarray(x,dtype='<f8').tobytes(order='C'))
def train(roster,targets,fetch,*,estimator):
    """The caller explicitly supplies all and only the training members."""
    need(set(roster)==set(targets) and {s for s,g in roster.values()}=={'FI','NO','SE'},'training roster')
    plots=sorted({g for s,g in roster.values()})
    need(plots and all(g and len({s for s,k in roster.values() if k==g})==1 for g in plots),'plot membership')
    code={g:i for i,g in enumerate(plots)}
    counts=Counter();ordered=[];truth=[];features=sha256();rows=[]
    for t in sorted(roster):
        s,g=roster[t]
        xyz=fetch(t)
        H,cloud=check_cloud(xyz)
        ordered.append([t,list(xyz.shape),cloud])
        grid=np.r_[.6,1.3,np.arange(2,math.ceil(H)+3)]
        grid.setflags(write=False)
        y=refit_s.targets(targets[t],grid)
        truth.append([t,identity(targets[t])])
        x=np.asarray(estimator.extract(xyz,s,grid),dtype=np.float32)
        need(x.ndim==2 and len(x)==len(y) and np.isfinite(x).all(),'training features')
        features.update(x.tobytes(order='C'))
        rows.append((x,y,code[g]));counts[s]+=1
    fit=estimator.fit(rows,mix.STEM_SEED)
    note=dict(train=identity(roster),points=identity(ordered),refs=identity(truth),model=identity(state(fit)),
              meta=dict(trees=dict(counts),groups=len(code),features=features.hexdigest()))
    return fit,note

def rebuild(branch,stem,receipts,fetch,model,*,estimator):
    """Use the new parent output and the original, unmodified point sequences."""
    parents=io.parse(stem,io.STEM)
    need(list(parents)==list(io.parse(branch,io.BRANCH)) and set(parents)==set(receipts),'parent order')
    sources={t:v['source'] for t,v in receipts.items()}
    need(set(sources.values())=={'NO','FI','SE'},'missing country')
    need(list(parents)==sorted(parents,key=lambda k:k+'.laz'),'noncanonical parent order')
    pending=[];clouds=[];details=[]
    def point(t):
        need(not pending and t==list(parents)[len(clouds)],'unexpected point access')
        x=fetch(t);height,identity_xyz=check_cloud(x)
        need(height==receipts[t]['top'] and len(parents[t])==receipts[t]['grid'],'mismatched parent scan')
        # The parent includes shape, one NUL and the ordered little-endian float64 bytes.
        parent_id=sha256(json.dumps(x.shape,separators=(',',':')).encode('ascii')+b'\0')
        parent_id.update(memoryview(np.ascontiguousarray(x,dtype='<f8')).cast('B'))
        need(parent_id.hexdigest()==receipts[t]['xyz_sha256'] and len(x)==receipts[t]['points'],
             'point sequence differs from parent')
        pending.append(t);clouds.append([t,identity_xyz])
        return x
    def attach(source,xyz,grid,old,peaks):
        t=pending.pop()
        need(source==sources[t] and np.array_equal(grid,[row[0] for row in parents[t]]) and
             np.array_equal(old,[row[1] for row in parents[t]]),'different grid or parent values')
        X=np.asarray(estimator.extract(xyz,source,grid),dtype=np.float32)
        need(X.ndim==2 and len(X)==len(grid) and np.isfinite(X).all(),'independent features')
        single=np.asarray(estimator.predict(model,X),np.float64)
        need(single.shape==old.shape and np.isfinite(single).all() and np.all((single>=0)&(single<2)),'independent profile')
        result=mix.blend(grid,old,grid,single,float(xyz[:,2].max()),source)
        details.append([t,digest(X.tobytes(order='C')),digest(single.astype('<f8').tobytes())])
        return result,peaks
    out,csv,blob,audit=io.build(branch,stem,sources,point,attach)
    need(not pending and len(clouds)==len(details)==len(parents) and out==branch,'changed whorls')
    trial=io.parse(csv,io.STEM)
    need(list(trial)==list(parents) and all([h for h,_,_ in trial[k]]==[h for h,_,_ in parents[k]] for k in parents),
         'changed diameter grid')
    audit.update(parent_branch=digest(branch),parent_stem=digest(stem),clouds=identity(clouds),
                 independent=identity(details),ratio=[9,1],digits=7,seed=mix.STEM_SEED)
    return out,csv,blob,audit
