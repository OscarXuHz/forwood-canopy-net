import numpy as np
from .. import _metrics as metrics
from .points import initial
from .refine import diameters,med,shape,unitclip,taper,slab
def make(p,k,seed=None):
    s=initial(p,k) if seed is None else seed
    d=diameters(p,s,k)
    for key,v in d.items():
        assert np.all(np.isfinite(v)), (k,key)
    assert np.all(np.diff(d['z'])>0)
    assert np.max(np.diff(d['D']))<1e-12
    return d

def isolate(p,seed):
    # Ignore disconnected top returns with a metre-scale empty band below them.
    n=min(len(p),max(100,int(len(p)*.001)))
    gap=np.where(np.diff(p[-n:,2])>1.15)[0]
    cut=len(p)-n+1+int(gap[0]) if gap.size else len(p)
    p=p[:cut]
    # Only a nearly symmetric crop with multiple distinct, simultaneous
    # trunk hypotheses has an identifiable crop-center prior.
    lo=np.min(p[:,:2],axis=0);hi=np.max(p[:,:2],axis=0)
    wh=hi-lo; mid=(lo+hi)*.5
    R=seed['rings'][seed['z']<=4.]
    d=np.linalg.norm(R[:,:,:2]-mid,axis=2)
    support=(R[:,:,6]>.26)&(R[:,:,13]>.44)
    rivals=np.sum((support&(d>.53)).any(1)&(support&(d<.27)).any(1))
    ambiguous=(wh.min()>.93*wh.max() and rivals>=2)
    return p,mid,rivals,ambiguous

def shell(p,g):
    # Pool sparse rings before estimating a radial mode. Stabilize the scale
    # with the lower quarter; temper dense crown returns by height-bin count.
    z=g['z'];H=float(g['H']);D=g['D'];q=g['qual'];X=g['Y'];obs=g['obs']
    rshape=shape(z,H)
    valid=(q>.08)&(z<.33*H)&(z>=.6)
    base=float(g['db'])
    if valid.any():
        base=.81*med(obs[valid]/rshape[valid],q[valid])+.19*base
    r0=.5*(.75*base*rshape+.25*D)
    support=np.zeros(len(z));raw=np.zeros(len(z));inner=np.zeros(len(z))
    for i,h in enumerate(z):
        if h>.83*H:continue
        s=slab(p,h,1.42)
        t=s[:,2]
        radius=np.hypot(s[:,0]-np.interp(t,z,X[:,0]),s[:,1]-np.interp(t,z,X[:,1]))
        r=radius-np.interp(t,z,r0)+r0[i]
        keep=(r<r0[i]+.21)&(t>.27)
        if keep.sum()<20:continue
        r=r[keep];dt=t[keep]-h
        w=s[keep,3]
        b=np.floor((dt+1.43)*4).astype(int)
        counts=np.bincount(b)
        w=np.clip(1.66-w,.48,1.15)*(1-.55*(dt/1.43)**2)/(15.+counts[b])**.78
        # A swept annulus with a linear-in-radius background (uniform area).
        bins=np.arange(-.30,.31,.004)+r0[i]
        mass=np.histogram(r,bins=bins,weights=w)[0]
        bins=(bins[1:]+bins[:-1])*.5
        trial=r0[i]+np.arange(-.070,.0701,.002)
        delta=bins[None,:]-trial[:,None]
        peak=np.exp(-.5*(delta/.039)**2)@mass
        floor=np.exp(-.5*(delta/.108)**2)@mass*.039/.108
        strength=(peak-.74*floor)/np.maximum(.045,trial)**.46
        prior=np.exp(-.5*((trial-r0[i])/.066)**2)
        j=np.argmax(np.where(trial>.033,strength*prior,-1.))
        raw[i]=2*trial[j]
        contrast=np.clip(1.7*(peak[j]-floor[j])/max(peak[j],1.e-8),0,1)
        support[i]=contrast**1.35*unitclip((len(r)-15)/165)*unitclip((.81-h/H)/.29)
        keep2=np.abs(r-trial[j])<.1
        if np.sum(keep2)>8:
            inner[i]=2*(np.quantile(r[keep2],.25)+.028)
    q2=.56*support
    prior=base*rshape
    q1=q*unitclip((.76-z/H)/.38)
    merged=(q1*obs+q2*raw+.004*prior)/(q1+q2+.004)
    result,u,_,_=taper(z,merged,np.hypot(q1,q2),H,base,True)
    return result,raw,inner,support,u,base

def resolve(p,k,seed=None,g=None):
    if seed is None:seed=initial(p,k)
    if g is None:g=make(p,k,seed)
    origH=float(g['H']);origXY=g['Y'][3,:2].copy()
    p,mid,rivals,amb=isolate(p,seed)
    detached=p[-1,2]<origH
    if detached:
        seed=initial(p,k)
        g=make(p,k,seed)
    switch=False
    if amb and np.linalg.norm(g['Y'][3,:2]-mid)>.33:
        # Re-propose locally, avoiding suppression of a fainter central stem.
        z=p[:,2]
        keep=(z>p[-1,2]*.69)|((p[:,0]-mid[0])**2+(p[:,1]-mid[1])**2<(.57+.079*z)**2)
        candidate=initial(p[keep],k)
        alt=make(p,k,candidate)
        good=(alt['z']<4.1)&(alt['qual']>.13)
        if good.sum()>=3 and np.linalg.norm(alt['Y'][3,:2]-mid)<.24:
            g=alt
            switch=True
    g['unpooled']=g['D'].copy()
    g['shell']=g['D'].copy();g['wall']=g['D'].copy();g['support']=g['qual'].copy()
    if metrics.source(k)=='NO':
        smooth,raw,inner,r,u,base=shell(p,g)
        g['db']=.3*float(g['db'])+.7*base
        g['D']=.27*g['D']+.73*smooth
        g['unc']=.27*g['unc']+.73*u
        g['shell']=raw;g['wall']=inner;g['support']=r
    rec=dict(raw_H=origH,H=float(g['H']),trim=bool(detached),rivals=int(rivals),
             candidate=bool(amb),switched=switch,mid=mid.tolist(),raw_xy=origXY.tolist(),xy=g['Y'][3,:2].tolist(),
             pooled=metrics.source(k)=='NO',pooled_change_mm=float(np.mean(g['D']-g['unpooled'])*1000))
    return g,rec

