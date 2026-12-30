"""Pure training/inference components. Callers explicitly supply their approved roles."""
from hashlib import sha256
from collections import Counter
import numpy as np
import bisect
import math


def need(condition,issue):
    if not condition:
        raise ValueError(issue)


def targets(measurements, grid):
    pairs=sorted((float(z),float(y)) for z,y in measurements)
    need(pairs and all(math.isfinite(z) and math.isfinite(y) and 0<=y<2 for z,y in pairs),
         'invalid training reference')
    need(len({v[0] for v in pairs})==len(pairs),'ambiguous reference')
    y=np.full(len(grid),np.nan)
    for i,h in enumerate(grid):
        if h>=2 and h>math.floor(pairs[-1][0]+1e-9):
            continue
        j=bisect.bisect_left(pairs,(h,))
        for k in (j,j-1):
            if 0<=k<len(pairs) and abs(pairs[k][0]-h)<=1e-9:
                y[i]=pairs[k][1]
                break
        else:
            if 0<j<len(pairs):
                (z0,d0),(z1,d1)=pairs[j-1],pairs[j]
                y[i]=d0+(d1-d0)*(h-z0)/(z1-z0)
    need(np.isfinite(y).any(),'no usable training measurements')
    return y


def fit(training,held,points,measurements,*,stem,adapter):
    """Roster values contain just (source, plot). Input callbacks are training-only."""
    a=set(training);b=set(held)
    need(a and b and a.isdisjoint(b),'invalid tree split')
    need(all(s in ('NO','SE','FI') and g for roster in (training,held)
             for s,g in roster.values()),'invalid role')
    grp=sorted(set(g for _,g in training.values()))
    need(set(grp).isdisjoint(g for _,g in held.values()),'overlapping plots')
    code={v:k for k,v in enumerate(grp)}
    digest=sha256();rows=[];counts=Counter()
    for key in sorted(a):
        country,group=training[key]
        xyz=points(key)
        need(xyz.ndim==2 and xyz.shape[1]==3 and len(xyz)>0
             and xyz.dtype==np.float64 and np.isfinite(xyz).all(),'invalid coordinates')
        xyz.setflags(write=False)
        top=float(xyz[:,2].max())
        need(3<top<120,'training height out of range')
        grid=np.r_[.6,1.3,np.arange(2,math.ceil(top)+3)]
        grid.setflags(write=False)
        y=targets(measurements(key),grid)
        x=np.asarray(stem.extract(xyz,country,grid),np.float32)
        need(x.ndim==2 and len(x)==len(y) and np.isfinite(x).all(),'nonfinite training features')
        digest.update(x.tobytes())
        rows.append((x,y,code[group]))
        counts[country]+=1
    params=stem.fit(rows,adapter.STEM_SEED)
    meta={'trees':dict(counts),'groups':len(grp),'features':digest.hexdigest()}
    return params,meta


def estimate(held,queries,params,*,stem,adapter):
    """Caller yields (key, cloud, heights, W29 diameters). Whorls are untouched."""
    seen=set()
    for key,xyz,z,base in queries:
        need(key in held and key not in seen,'invalid inference key')
        seen.add(key)
        country,_=held[key]
        xyz.setflags(write=False)
        val,_=adapter.predict_tree(country,xyz,z,base,(),params,stem_module=stem)
        yield key,z,val
    need(seen==set(held),'missing prediction')
