"""Probability curves to whorl positions. No train-time imports."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from bisect import insort
from metrics import f1
PRIMARY=('B','C','D','CD','BCD')
MODELS='BCDFGURTHN'
MAIN='CDFGHN'
STAGES=('CD','CDFG','CDFGU','CDFGR','CDFGT','CDFGH',MAIN)
RECIPES=PRIMARY+tuple('FGURTHN')+STAGES[1:]
POLICIES=tuple('main' if r==MAIN else r for r in RECIPES)+('A_main',)
FIXED=tuple('same_'+r for r in STAGES[1:])
REPORT=POLICIES+FIXED
THRESH=tuple(x/100 for x in range(4,71,2))
OPTIONS=[(mode,sigma,d) for mode in ('peak','dense') for sigma in (0,1.5,3)
        for d in ((8,10,13,16,20,25,30) if mode=='peak' else (10,13,16,20))]
def probability(P,recipe):
    return np.mean([P[m] for m in recipe],axis=0,dtype='f8')
def order(p,mode,sigma):
    if sigma:p=gaussian_filter1d(p,sigma,mode='reflect')
    ok=p>=THRESH[0]
    if mode=='peak' and len(p):
        ok &= (p>np.r_[-np.inf,p[:-1]]) & (p>=np.r_[p[1:],-np.inf])
    eligible=np.flatnonzero(ok)
    indices=eligible[np.argsort(-p[eligible],kind='stable')]
    return p,indices
def filter_peaks(z,ordered,d):
    p,indices=ordered
    blocked=bytearray(len(z))
    keep=[]
    for i in indices.tolist():
        if blocked[i]:continue
        keep.append((float(p[i]),float(z[i])))
        lo=max(0,i-d+1);hi=min(len(z),i+d)
        blocked[lo:hi]=b'\1'*(hi-lo)
    return keep
def decode(z,P,config):
    p=probability(P,config['recipe'])
    peaks=filter_peaks(z,order(p,config['mode'],config['sigma_cm']),config['d_cm'])
    return sorted(h for q,h in peaks if q>=config['threshold'])
def curve(z,P,recipe,ref):
    p=probability(P,recipe)
    cache={};out=[]
    for mode,sigma,d in OPTIONS:
        if (mode,sigma) not in cache:cache[mode,sigma]=order(p,mode,sigma)
        peaks=filter_peaks(z,cache[mode,sigma],d)
        points=[];j=0;score=0.;scores=[]
        for t in THRESH[::-1]:
            n=j
            while j<len(peaks) and peaks[j][0]>=t:
                insort(points,peaks[j][1]);j+=1
            if n!=j:score=f1(ref,points)
            scores.append(score)
        out.append(scores[::-1])
    return np.asarray(out)
def select(scores,policy):
    r=PRIMARY if policy=='A_main' else (MAIN,) if policy=='main' else (policy,)
    values=scores[[RECIPES.index(k) for k in r]]
    i,j,k=[int(x) for x in np.unravel_index(values.argmax(),values.shape)]
    mode,sigma,d=OPTIONS[j]
    return dict(recipe=r[i],mode=mode,sigma_cm=sigma,d_cm=d,threshold=THRESH[k],inner_f1=float(values[i,j,k]))
