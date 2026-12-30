"""Tree-level out-of-fold predictions. No validation diameters or heights passed to fits."""
import csv,io,zipfile,os,resource
import numpy as np
from scipy.ndimage import gaussian_filter1d,median_filter
from .geometry import ZIP, TRAIN, source, ids
from .refine import taper

GRID=np.r_[0.,.6,1.3,np.arange(2.,61.)]
def partition(keys):
    return {k:i%5 for s in ('FI','NO','SE') for i,k in enumerate(sorted(x for x in keys if source(x)==s))}
def profiles(z,allowed):
    rows={k:[] for k in allowed}
    with z.open(TRAIN+'stem_references.csv') as csvfile:
        for a in csv.DictReader(io.TextIOWrapper(csvfile,encoding='utf-8-sig')):
            if a['TreeID'] in allowed and a['Z'].strip() and a['D'].strip():
                rows[a['TreeID']].append((float(a['Z']),float(a['D'])))
    return {k:np.array(sorted(v)).T for k,v in rows.items()}
def features(k,m):
    no=source(k)=='NO'
    H=m[0,16];h=m[:,0]
    q=GRID[GRID<H]
    t=q/H; u=1-t; shape=taper(np.maximum(q,.45),H)
    def smooth(a,s=2):
        return gaussian_filter1d(a,s,mode='nearest')
    def at(a,s=2):
        return np.interp(q,h,smooth(a,s))
    raw=2*m[:,3];new=m[:,18];reg=m[:,19]
    a=m[:,20];cov=m[:,21];frac=m[:,22];num=m[:,23];err=m[:,24]
    r=median_filter(new,3)
    db=np.median(r[3:7]/taper(h[3:7],H))
    d4=np.median(r[10:19]/taper(h[10:19],H))
    # A flexible base taper plus local departures measured from the cloud.
    size=.50*db+.50*d4 if no else .27*db+.73*d4
    prior=size*shape
    sigma=4.2 if no else 1.7
    arc=at(cov,sigma)
    conf=np.clip((arc-.25)/.55,0,1)*np.clip(at(frac)*1.8,0,1)*np.clip(at(num)/100,0,1)
    gap=at(r,sigma)-prior
    lim=.045 if no else .030
    credible=conf/(1+(gap/lim)**4)
    if no:
        base=prior+.32*credible*np.clip(gap,-.045,.045)
    else:
        base=prior+np.clip(gap,-.04,.04)*(.15+.85*credible)
        root=q<=1.3
        base[root]=at(r,.78)[root]
    f=[]
    def add(value,scale=1.):
        f.append(np.clip(np.broadcast_to(value,t.shape),-3,3)*scale)
    def byheight(value,w=1.):
        add(value*shape,w)
        add(value*4*t*u,w*.65)
        add(value*9*t**4*u,w*.58)
    add(np.ones(len(t)),1.5)
    add(shape,2);add(t,1.3)
    add(np.exp(-np.maximum(q-.6,0)/.75),1.55)
    add(np.exp(-np.maximum(q-1.3,0)/2.5))
    add(q==.6,.83);add(q==1.3,.53)
    for knot in np.linspace(.1,1,7):
        add(np.exp(-.5*((t-knot)/.14)**2),1.3)
    byheight((size-.28)/.08,1.7)
    byheight((H-25)/5,.78)
    byheight((db-d4)/(.035 if no else .018),1.12)
    byheight((size/H-.011)/.003,.68)
    byheight((np.median(raw[3:8])-db)/(.04 if no else .008),.66)
    if not no:
        byheight(float(source(k)=='SE'),1.25)
        byheight(float(m[0,17]),.52)
        for g in '123467':
            byheight(float(k.startswith(g)),.36)
    else:
        # Diameter inferred from several quantiles of the radial return cloud.
        for col in (25,26,27,28,29):
            byheight((np.median(new[3:13]+2*m[3:13,col])-db)/.06,.58)
        byheight((np.median(err[3:15])-.022)/.006,.57)
        byheight(np.log1p(np.median(num[4:20]))-5,.46)
        add((db-.3)/.10*np.exp(-np.maximum(q-.6,0)/1.1),.84)
    for rel in (.23,.38,.53,.68,.81):
        win=np.abs(h/H-rel)<.066
        x=np.median((r-size*taper(h,H))[win])
        strength=np.mean(cov[win]*np.minimum(1,num[win]/70))
        v=np.clip(x/(.035 if no else .021),-1.7,1.7)*strength
        add(v*np.exp(-.5*((t-rel)/.23)**2),1.35)
        add(v*4*t*u,.75)
    for p,w in [(r,1.4),(reg,.85),(raw,.70),(a,.55)]:
        delta=(at(p,sigma)-prior)/(.05 if no else .025)
        add(delta,w);add(delta*conf,w);add(delta*credible,w)
        add(delta*t,w*.55)
        add((at(p,1)-at(p,4))/(.024 if no else .01),.44*w)
    add((at(r,.6)-base)/.012,.45)
    add(credible,1.3);add(credible*gap/.02,1.35)
    add((prior-base)/.015,1.3)
    add(arc-.65,1.4);add(conf);add(t*conf)
    add(at(frac)-.7);add((at(err)-.008)/.006,.64)
    add((at(np.log1p(num))-5)*.5,.5)
    add(at(m[:,33])/.06,.36)
    for col in (25,26,27,28,29):
        val=at(m[:,col],sigma)/(.040 if no else .014)
        add(val,.60);add(val*conf,.5);add(val*t,.35)
    canopy=m[:,34]; weights=np.cumsum(canopy)/max(1,canopy.sum())
    add(at(weights),.78);add(at(np.log1p(canopy))*.25,.35)
    byheight((np.interp(.5,weights,h)/H-.6)*5,.46)
    X=np.array(f).T
    assert np.all(np.isfinite(X))
    return q,base,X
def fit_residuals(train,feat,targets,no):
    XX=[]; YY=[]
    for k in sorted(train):
        q,b,X=feat[k];z,d=targets[k]
        mask=(q>=max(.6,z.min()))&(q<=z.max())
        XX.append(X[mask]);YY.append(np.interp(q[mask],z,d)-b[mask])
    X=np.vstack(XX);y=np.concatenate(YY)
    assert np.isfinite(y).all()
    models=[]
    for reg in ([34,125] if no else [9,48]):
        w=np.ones(len(y))
        for _ in range(4):
            B=X.T*w
            beta=np.linalg.solve(B@X+reg*np.eye(X.shape[1]),B@y)
            w=1/np.sqrt(1+((X@beta-y)/(.036 if no else .017))**2)
        models.append(beta)
    return models
def apply_residuals(keys,feat,models,no):
    predictions={k:[] for k in keys}
    for beta in models:
        for k in keys:
            q,b,A=feat[k]
            predictions[k].append(b+A@beta)
    for k in keys:
        q,b,A=feat[k]
        p=np.mean(predictions[k],0)
        # Suppress short upward jumps without forcing a hard cone.
        if len(q)>4:
            sm=gaussian_filter1d(p,.87 if no else .59,mode='nearest')
            p[3:-1]=sm[3:-1]
            p[2]=.78*p[2]+.22*sm[2]
        from scipy.optimize import isotonic_regression
        p[0]=max(p[0],p[1])
        p=isotonic_regression(p,increasing=False).x
        out=np.zeros(len(GRID))
        out[:len(q)]=np.clip(p,0,.9)
        yield k,out

def predict(keys,train,feat,targets,no):
    return apply_residuals(keys,feat,fit_residuals(train,feat,targets,no),no)
