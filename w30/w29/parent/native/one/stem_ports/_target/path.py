"""Point-only main-stem localization. Never fit across files."""
import numpy as np
from .. import _metrics as metrics

def shape(z,H):
    t=np.minimum(z/H,1.)
    return np.interp(t,[0,.05,.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,1],
                     [1.043,1.,.952,.884,.818,.747,.666,.565,.458,.333,.183,.096,0])*(1+.14*np.exp(-z/.61))

def med(x,w):
    order=np.argsort(x)
    return x[order[min(len(order)-1,np.searchsorted(np.cumsum(w[order]),w.sum()*.5))]]

def track(s,sparse):
    H=float(s['H'])
    zz=s['z']
    ring=s['rings']
    j,k=np.nonzero(ring[:,:,6]>.065)
    if len(j)==0:
        j,k=np.unravel_index(np.argmax(ring[:,:,6]),ring.shape[:2])
        j,k=np.array([j]),np.array([k])
    C=ring[j,k]
    z=zz[j]
    apex=s['apex']
    d=np.linalg.norm(C[:,:2]-apex,axis=1)
    taper=shape(z,H)
    # Select a path through the competing rings. Every link pays a position and
    # radius innovation cost; weak isolated rings must beat the gap alternative.

    value=(C[:,6]*(.68+.32*C[:,13])-.105)*np.clip(1.25-.62*z/H,.55,1)
    value-=.038*np.minimum(5.,(d/(.42+.055*(H-z)))**2)
    value-=.05*np.minimum(8.,np.log((C[:,2]+.006)/(.0057*H*taper+.006))**2*3)
    scores=np.full(len(j),-np.inf)
    prev=np.full(len(j),-1)
    for h in np.unique(j):
        lo,hi=np.searchsorted(j,[h,h+1])
        prevlo=np.searchsorted(j,h-12)
        u=slice(lo,hi)
        best=-.085*np.minimum(20,z[u]-.50)-.065*(d[u]/(1+.04*H))**2
        if lo>prevlo:
            v=slice(prevlo,lo)
            gap=z[u,None]-z[v]
            jump=np.sum((C[u,None,:2]-C[v,:2])**2,axis=2)
            expected=(taper[u,None]-taper[v])*.0056*H
            dr=C[u,None,2]-C[v,2]-expected
            # Wider allowance at root flare and for sparse swaths.
            pos_sigma=(.022 if sparse else .007)+gap*.050
            rad_sigma=(.011 if sparse else .0045)+gap*(.0046+.008*(z[v]<1.5))
            loss=.09*jump/pos_sigma**2+.095*(dr/rad_sigma)**2+.016*np.maximum(0,gap-.5)
            trial=scores[v]-loss
            a=np.argmax(trial,axis=1)
            win=trial[np.arange(hi-lo),a]
            prev[u]=np.where(win>best,a+prevlo,-1)
            best=np.maximum(best,win)
        scores[u]=value[u]+best
    endpoint=scores-.092*np.minimum(15,(d/(.24+.065*(H-z)))**2)
    i=int(np.argmax(endpoint)); path=[]
    while i>=0:
        path.append(i)
        i=prev[i]
    path=np.array(path[::-1])
    sel=j[path]
    A=np.zeros((len(zz),16))
    A[sel]=C[path]
    ids=np.full(len(zz),-1)
    ids[sel]=k[path]
    return A,ids

def smooth(z,y,wt,mu,lam1,lam2,ridge=1.e-6,limit=None,iters=5):
    # Penalized differences around the prior. Robustify as a function of
    # residuals only. Knots are equally spaced at 0.5 m.
    n=len(z)
    I=np.eye(n)
    D1=np.diff(I,axis=0)
    D2=np.diff(D1,axis=0)
    M=D1.T@(np.broadcast_to(lam1,n-1)[:,None]*D1)+D2.T@(np.broadcast_to(lam2,n-2)[:,None]*D2)
    M[np.diag_indices(n)]+=ridge
    base=wt.copy()
    for j in range(iters if limit is not None else 1):
        u=mu+np.linalg.solve(M+np.diag(wt),wt*(y-mu))
        if limit is not None: wt=base/np.sqrt(1+((u-y)/limit)**2)
    return u

def initialize(s,k):
    sparse=metrics.source(k)=='NO'
    z=s['z']; H=float(s['H']); t=z/H
    A,ids=track(s,sparse)
    wt=np.clip((A[:,6]-.09)*1.55,0,1)**1.5 *(.35+.65*A[:,13])
    wt*=np.clip(2.7-2.45*t,.20,1)
    f=shape(z,H)
    valid=(wt>.02)&(z<.82*H)
    dscale=.0114*H
    if valid.any():
        dscale=np.clip(med(2*A[valid,2]/f[valid],wt[valid]),.0054*H,.022*H)
    taper=dscale*f*.5
    # Initial path gives the likely stem, so a detached high ring receives
    # limited leverage relative to measured cross sections and tip continuity.
    confidence=wt/(1+((A[:,2]-taper)/(.029+.021*sparse))**4)
    base=np.stack([np.interp(z,z[ids>=0],A[ids>=0,i]) for i in range(2)],axis=1)
    apex=s['apex']
    center=np.zeros_like(base)
    for dim in range(2):
        obs=A[:,dim].copy()
        cw=confidence.copy()
        obs[-1]=apex[dim]
        cw[-1]=.03 if sparse else .008
        center[:,dim]=smooth(z,obs,cw,np.linspace(base[0,dim],apex[dim],len(z)),
             .10 if sparse else .032,9 if sparse else .54,ridge=.00005,limit=.048)
    radius=smooth(z,A[:,2],confidence,taper,.5 if sparse else .16,3.0 if sparse else .52,
                  ridge=.015+.12*t**8,limit=.012)
    return np.c_[center,np.maximum(radius,.008)],A,ids,wt,dscale
