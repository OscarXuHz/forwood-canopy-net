"""Label-free B estimator. All distances in metres, points as N x 3."""
import numpy as np
from math import ceil
from functools import lru_cache

def taper(z,H,dbh):
    u=np.clip((z-1.3)/max(H-1.3,2),0,1)
    return dbh*(1-u**1.48)**.84*(1+.095*np.maximum(1.3-z,0)**1.7)

def grid(zmax):
    return np.arange(10*max(60,ceil(zmax)+5)+1)/10

def select(x,n,rng):
    return x if len(x)<=n else x[rng.choice(len(x),n,replace=False)]

def norm(x):
    return np.sqrt((x*x).sum(axis=-1)+1e-16)

def segment(x,z,d,ctr=None,v=None,limit=10.):
    a,b=np.searchsorted(x[:,2],[z-d,z+d])
    p=x[a:b,:2]
    if ctr is not None:
        p=p-(x[a:b,2:]-z)*v
        p=p[np.max(np.abs(p-ctr),axis=1)<limit]
    return p

def core(p):
    if not len(p): return np.zeros(2)
    ij=np.floor(p/.12).astype('int64')
    bins,count=np.unique(ij[:,0]*1000000+ij[:,1],return_counts=True)
    codes=ij[:,0]*1000000+ij[:,1]
    top=bins[np.argsort(count)[-18:]]
    c=np.array([np.mean(p[codes==t],axis=0) for t in top])
    return c[np.argmax(np.array([(norm(p-a)<.34).sum() for a in c]))]

def consensus(p,rng,prior=None,expected=.13):
    # Circumcircles of actual triplets, score by angular support and lack of interior returns.
    if len(p)<6: return None
    boot=prior is None
    n=640 if boot else 62
    a,b,c=p[rng.integers(len(p),size=(3,n))]
    b,c=b-a,c-a
    det=2*(b[:,0]*c[:,1]-b[:,1]*c[:,0])
    det[abs(det)<1e-9]=np.inf
    d=(b*b).sum(axis=1); f=(c*c).sum(axis=1)
    shift=np.column_stack((d*c[:,1]-f*b[:,1],b[:,0]*f-c[:,0]*d))/det[:,None]
    R=norm(shift)
    C=a+shift
    valid=(R<.56)&(R>(.021 if boot else .009))
    if not boot:
        valid &= (norm(C-prior[:2])<.07)&(abs(R-prior[2])<.049)
        C=np.vstack((C[valid],prior[:2])); R=np.r_[R[valid],prior[2]]
    else:
        C,R=C[valid],R[valid]
    if not len(R):return None
    q=select(p,330 if boot else 175,rng)
    x=q[:,0]-C[:,0,None]; y=q[:,1]-C[:,1,None]
    e=np.sqrt(x*x+y*y)-R[:,None]
    tol=.013 if boot else .011
    m=abs(e)<tol
    count=m.sum(axis=1)
    interior=(e< -tol*1.5).sum(axis=1)
    i,j=np.where(m)
    sector=((np.arctan2(y[i,j],x[i,j])+np.pi)*(12/(2*np.pi))).astype(int)%12
    cov=np.bincount(12*i+sector,minlength=12*len(R)).reshape(-1,12)
    circ=np.minimum(1,cov/(1+count[:,None]/45)).sum(axis=1)/12
    merit=(count+.25*(abs(e)<.006).sum(axis=1)-interior*1.7)*(.30+circ)
    if not boot:
        merit-=np.maximum(merit.max(),len(q)*.08)*(.32*(norm(C-prior[:2])/.028)**1.5+.64*(np.abs(R-prior[2])/.02)**1.5)
    else: merit*=np.exp(-.24*abs(np.log(R/expected)))
    t=merit.argmax()
    return np.r_[C[t],R[t]],merit[t]/len(q)

def fit_circle(p,start,base=None,sd=.011,steps=6):
    if len(p)<6: return start.copy(),0.
    t=start.copy()
    for j in range(steps):
        dx=p-t[:2]; r=norm(dx); e=r-t[2]
        J=np.column_stack((dx/r[:,None],np.ones(len(dx))))
        u=sd*(1+.85*(j==0))
        w=1/(1+(e/u)**2)**1.7
        w[e>1.6*u]*=.35
        a=J.T*w
        W=w.sum()
        mat=a@J; rhs=a@e
        if base is not None:
            penalty=(W+4)*np.array([.017,.017,.04])
            mat+=np.diag(penalty); rhs+=penalty*(base-t)
        else:mat+=np.eye(3)*.002*(W+1)
        delta=np.linalg.solve(mat,rhs)
        t+=np.clip(delta,-.012,.012)
        t[2]=max(.003,t[2])
    ok=abs(e)<max(.012,sd)
    N=ok.sum()
    cover=np.unique(np.floor(np.arctan2(dx[ok,1],dx[ok,0])*8/np.pi)).size/16
    quality=(N/(N+12))*cover*np.minimum(1.,N/(.42*len(p)+1))*np.exp(-3.*(e<-.021).sum()/(N+1))
    return t,quality

def anchor(x,H,rng):
    seeds=[]
    for z in [.7,1.3,2.,2.8,3.7,4.8]:
        if z>=H*.75:continue
        p=select(segment(x,z,.145),9000,rng)
        if len(p)<15:continue
        a=core(p)
        r=norm(p-a)
        pp=p[r<.68]
        if len(pp)<12:continue
        q=select(pp,2500,rng)
        out=consensus(q,rng,expected=np.clip(H*.0056,.047,.25))
        if out is None:continue
        t,s=out
        t,w=fit_circle(q,t,sd=.018)
        seeds.append((z,t,w*max(s,.01)))
    if not seeds: return None
    zs,ts,ws=map(np.array,zip(*seeds))
    near=norm(ts[:,None,:2]-ts[None,:,:2])<.045+.10*abs(zs[:,None]-zs)
    same=abs(ts[:,None,2]-ts[:,2])<.012+.011*abs(zs[:,None]-zs)
    k=np.argmax(ws**.55*(.03+(near*same)@np.sqrt(ws)))
    use=near[k]&same[k]
    if ws[k]<.002 or not .018<ts[k,2]<.55: return None
    dz=zs[use]-zs[k]
    ww=ws[use]**.5
    slope=(ww*dz)@(ts[use,:2]-ts[k,:2])/(.01+ww@(dz**2))
    return zs[k],ts[k],np.clip(slope,-.25,.25)

@lru_cache(maxsize=12)
def penalty(n,lam):
    diff=np.diff(np.eye(n),n=2,axis=0)
    return lam*(diff.T@diff)

def smooth(obs,w,lam,prior,weight=.01):
    M=penalty(len(w),lam)+np.diag(w+weight)
    if obs.ndim==2: w=w[:,None]
    return np.linalg.solve(M,w*obs+weight*prior)

def track(x,H,seed,rng):
    z0,t0,v0=seed
    z=np.arange(round(H*5)+1)/5
    k=np.argmin(abs(z-z0))
    a=np.empty((len(z),3)); w=np.zeros(len(z))
    prior=taper(z,H,t0[2]/max(taper(z0,H,1.),.61))
    for sign in [1,-1]:
        t=t0.copy(); v=v0.copy()
        for i in range(k,len(z) if sign==1 else -1,sign):
            L=(z[i]-z0 if i==k else sign*.2)
            mu=t[:2]+L*v
            rad=t[2]+(prior[i]-prior[i-sign] if i!=k else 0.)
            rad=max(.007,.96*rad+.04*prior[i])
            base=np.r_[mu,rad]
            p=select(segment(x,z[i],.137,mu,v,rad+.078),1100,rng)
            p=p[abs(norm(p-mu)-rad)<.068]
            guess=consensus(p,rng,base)
            start=guess[0] if guess is not None else base
            f,c=fit_circle(p,start,base,sd=.012,steps=5)
            diff=f-base
            c*=np.exp(-.5*((norm(diff[:2])/.036)**2+(diff[2]/.026)**2))
            blend=min(1,c*4.5)
            t=base+blend*diff
            t[2]=np.clip(t[2],max(.004,.48*prior[i]),prior[i]*1.55+.017)
            if i!=k: v=np.clip(.96*v+.25*blend*diff[:2]/L,-.26,.26)
            a[i]=t; w[i]=c
    axis=smooth(a[:,:2],w,4.,a[:,:2],.025)
    return z,axis,a[:,2],w,prior

def refine(x,z,axis,rads,rng,dz):
    v=np.gradient(axis,.2,axis=0)
    stat=np.zeros((len(z),15))
    ctr=axis.copy()
    for i,(h,c,r) in enumerate(zip(z,axis,rads)):
        p=select(segment(x,h,dz,c,v[i],r+.075),3200,rng)
        # Orthogonal distances to the inclined axis in its normal plane
        delta=p-c
        p=c+delta-np.outer(delta@v[i],v[i])/(1+v[i]@v[i]+np.sqrt(1+v[i]@v[i]))
        p=p[abs(norm(p-c)-r)<.053]
        t,w=fit_circle(p,np.r_[c,r],np.r_[c,r],sd=.009,steps=6)
        ctr[i]=t[:2]
        d=p-t[:2]; rr=norm(d); e=rr-t[2]
        ok=(e<.023)&(e>-.028)
        stat[i,0:5]=t[2],w,len(p),ok.sum(),norm(c-t[:2])
        if ok.sum()<8:
            stat[i,5:10]=t[2];continue
        ang=np.arctan2(d[ok,1],d[ok,0])
        bins=(ang*16/np.pi+16).astype(int)%32
        freq=np.bincount(bins,minlength=32)
        wt=(1/(1+(e[ok]/.016)**2))/np.maximum(1,freq[bins])**.78
        A=np.column_stack((np.ones(len(ang)),np.cos(ang),np.sin(ang),np.cos(2*ang),np.sin(2*ang)))
        q=np.linalg.solve((A.T*wt)@A+np.diag([.01,.04,.04,.09,.09])*wt.sum(),(A.T*wt)@e[ok])
        order=np.argsort(rr[ok])
        cdf=np.cumsum(wt[order])/wt.sum()
        stat[i,5:9]=np.interp([.15,.32,.5,.81],cdf,rr[ok][order])
        stat[i,9:]=[t[2]+q[0],norm(q[3:]),freq.astype(bool).mean(),np.mean(e<-.02),np.mean(e>.02),np.std(e[ok])]
    return ctr,stat

def estimate(x):
    rng=np.random.default_rng(41129)
    x=np.asarray(x,dtype=float)
    assert x.ndim==2 and x.shape[1]==3 and len(x) and np.isfinite(x).all()
    x=x[np.argsort(x[:,2])]
    H=max(2.,x[-1,2])
    seed=anchor(x,H,rng)
    if seed is None:
        z=np.arange(round(H*5)+1)/5; axis=np.zeros((len(z),2))
        d=taper(z,H,np.clip(H*.011,.05,.6))
        s=np.zeros((len(z),15)); s[:,0]=d/2; s[:,5:10]=d[:,None]/2
        return dict(H=H,z=z,axis=axis,raw=d/2,w=z*0,prior=d/2,s=s,broad=s,geo=d,fail=1)
    z,axis,r,w,prior=track(x,H,seed,rng)
    C,b=refine(x,z,axis,r,rng,.216)
    axis=smooth(C,b[:,1],2.8,axis,.033)
    r1=smooth(b[:,0],b[:,1],12.,r,.028)
    _,s=refine(x,z,axis,r1,rng,.097)
    # Preserve real local shape in clear sections. Anchor unobservable lengths to an
    # adaptive taper obtained by extending the last reliable relative radius.
    strength=.38*b[:,1]+.62*s[:,1]
    obs=(.38*b[:,1]*(.45*b[:,0]+.55*b[:,9])+.62*s[:,1]*(.45*s[:,0]+.55*s[:,9]))/(strength+1e-9)
    ok=(strength>.18)&(prior>.018)
    ratio=np.ones_like(z)
    if ok.any():
        ratio=np.interp(z,z[ok],np.clip(obs[ok]/prior[ok],.58,1.5))
    guide=prior*ratio
    reg=.004+.13*(z/H)**8
    for loop in range(3):
        residual=abs(obs-(guide if loop==0 else fitted))
        weight=strength**1.45/(1+(residual/(.025 if loop==0 else .009))**2)
        fitted=smooth(obs,weight,12.,guide,reg)
    return dict(H=H,z=z,axis=axis,raw=r,w=w,prior=prior,s=s,broad=b,geo=np.maximum(.0,2*fitted),fail=0)

def baseline(data):
    h=float(data['H']); z=grid(h)
    return z,np.interp(z,data['z'],data['geo'],right=0.)
