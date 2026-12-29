"""Refine a coherent 3D axis, then measure diameter and quantify local ambiguity."""
import numpy as np
from .path import initialize,shape,smooth,med
from .points import measure,slab
from .. import _metrics as metrics

def unitclip(x): return np.clip(x,0,1)

def quality(a,sparse):
    score,fill,cov,vert,inside,out,sig,shape_,n,purity=a[:,6:].T
    # Independent angular and vertical coverage; hollow center and clean shell.
    sat=unitclip(np.sqrt(n/(65 if sparse else 240)))
    q=(.15+.85*shape_)*(.42+.58*cov)*(.22+.78*vert)*sat
    q*=np.sqrt(.10+.90*fill)*purity**.8
    return q

def axis(p,s,k):
    sparse=metrics.source(k)=='NO'
    z=s['z']; H=float(s['H'])
    X,A,idx,wt,d0=initialize(s,k)
    f=shape(z,H)
    r0=.5*f*d0
    orig=X.copy()
    # Loose local fit admits further rings close to the path even when the
    # dense background dominated the unconstrained slice proposals.
    step=np.gradient(X,.5,axis=0)
    step[:,2]=np.clip(step[:,2],-.027,-.0003)
    Y=np.c_[X,step]
    B=np.array([measure(p,h,.84 if sparse else .26,sparse,a,.035 if sparse else .013,
                        .010,.012,.08,.72,.73) for h,a in zip(z,Y)])
    q=quality(B,sparse)
    shift=np.linalg.norm(B[:,:2]-X[:,:2],axis=1)
    q*=np.exp(-.5*(shift/(.056 if sparse else .032))**2)
    q/=1+((B[:,2]-X[:,2])/(.024 if sparse else .014))**4
    q/=1+((B[:,2]-r0)/(.043 if sparse else .029))**4
    qw=q+wt*.08
    for dim in range(3):
        y=(q*B[:,dim]+wt*.08*A[:,dim])/(qw+1.e-9)
        X[:,dim]=smooth(z,y,qw,orig[:,dim],
                     .045 if sparse else .008,4. if sparse else .21,
                     ridge=.002 if dim!=2 else .011,limit=.018 if dim==2 else .025)
    X[:,2]=np.maximum(.006,X[:,2])
    step=np.gradient(X,.5,axis=0)
    step[:,2]=np.clip(step[:,2],-.027,-.0003)
    return np.c_[X,step],B,q,idx,wt,d0

def local_stats(p,z,w,a,sparse,noise):
    t=slab(p,z,w)
    dz=t[:,2]-z
    x=t[:,0]-a[0]-dz*a[3]
    y=t[:,1]-a[1]-dz*a[4]
    mask=(x*x+y*y)<(.6+a[2])**2
    x=x[mask];y=y[mask];dz=dz[mask]; weights=t[mask,3]
    d=np.sqrt(np.maximum(0,x*x+y*y-(x*a[3]+y*a[4])**2/(1+a[3]**2+a[4]**2)))
    err=d-a[2]-a[5]*dz
    ok=np.abs(err)<2.25*noise
    inside=np.sum(err<-2.25*noise)
    outside=np.sum((err>2.25*noise)&(err<.16))
    if ok.sum()<8:
        return [0.]*11
    e=err[ok]; ang=np.arctan2(y[ok],x[ok])
    w0=weights[ok]/(1+(e/noise)**2)
    sector=np.floor((ang+np.pi)*24/(np.pi*2)).astype('i')%24
    n=np.bincount(sector,weights=w0,minlength=24)
    w0/=(n[sector]+n.mean()*.13)
    w0/=w0.sum()
    # Low-order harmonic departures from circularity; estimates remain in m.
    harm=np.sum((e*w0)[:,None]*np.c_[np.cos(2*ang),np.sin(2*ang)],axis=0)
    mean=np.dot(e,w0)
    return [*np.quantile(e,[.1,.25,.5,.75,.9]),mean,np.linalg.norm(harm)*2,
            np.mean(weights[ok]),inside/len(e),outside/len(e),np.max(n)/(np.sum(n)+1e-8)]

def perp(p,s,k,axis_data):
    X,B,q,idx,wt,d0=axis_data
    H=float(s['H']); zz=s['z']
    sparse=metrics.source(k)=='NO'
    z=np.sort(np.r_[zz,.6,1.3])
    if sparse:
        scales=(.40,.83,1.40)
        noise=(.028,.034,.044)
    else:
        scales=(.079,.166,.34)
        noise=(.0080,.0105,.0160)
    initial=np.column_stack([np.interp(z,zz,x) for x in X.T])
    gs=[];stats=[]
    for h,a in zip(z,initial):
        one=[]
        for i,(w,b) in enumerate(zip(scales,noise)):
            # A short slice measures the local surface, a longer one suppresses
            # branch clusters and re-estimates direction and taper.
            reg=[.012,.003,.003][i]*(1.6 if sparse else 1.)
            c=measure(p,h,w,sparse,a,b,reg,.5*reg,[.46,.105,.031][i],
                      [1.5,.72,.25][i],[.94,.78,.46][i])
            one.append(c)
        gs.append(one)
        stats.append(local_stats(p,h,scales[1],one[1],sparse,noise[1]))
    return z,initial,np.array(gs),np.array(stats)

def pava(y,w):
    m=[]; j=[]; v=[]
    for h,(a,b) in enumerate(zip(y,w)):
        m.append(a);j.append(h);v.append(b)
        while len(m)>1 and m[-2]<m[-1]:
            denom=v[-1]+v[-2]
            m[-2]=(v[-1]*m[-1]+v[-2]*m[-2])/denom
            v[-2]=denom
            m.pop();j.pop();v.pop()
    u=np.empty_like(y)
    for a,i,k in zip(m,j,j[1:]+[len(y)]):u[i:k]=a
    return u

def taper(z,obs,qual,H,db,sparse):
    # A weak conifer taper mean plus correlated departures. The first terms
    # describe scale and curvature; the shorter terms allow butt swell and
    # local variation. All variances in square metres.
    t=z/H
    f=shape(z,H)
    d0=db*f
    gap=np.abs(z[:,None]-z[None,:])
    def matern(length):
        x=np.sqrt(3.)*gap/length
        return (1+x)*np.exp(-x)
    u=unitclip((H-z)/(.23*H))
    basis=np.c_[.16*f,.082*f*(t-.3)*3.5,.055*np.sin(np.pi*t),.16*np.exp(-z/.75)]
    K=db**2*(basis@basis.T+(.055**2*matern(4.4)+.018**2*matern(1.75)+.005**2*matern(.44))*np.outer(u,u))
    K+=.006**2*np.outer(np.exp(-z/2.5),np.exp(-z/2.5))*matern(.42)
    if sparse:
        scale=.0070+.0052/(qual+.065)**1.22
    else:
        scale=.00084+.00094/(qual+.031)**1.36
    scale=np.where(qual<.018,1.,scale)
    base=scale.copy()
    for it in range(4):
        M=K+np.diag(scale**2)
        alpha=np.linalg.solve(M,obs-d0)
        est=d0+K@alpha
        var=np.maximum(0,np.diag(K-K@np.linalg.solve(M,K)))
        loo=alpha/np.maximum(1e-9,np.diag(np.linalg.inv(M)))
        scale=base*(1+(loo/(2.35*base+.005))**2)**.38
    final=pava(est,1./(var+.002**2))
    final=np.clip(final,.002,.85)
    return final,np.sqrt(var),est,scale

def diameters(p,s,k):
    sparse=metrics.source(k)=='NO'
    H=float(s['H'])
    ax=axis(p,s,k)
    X,B,q,idx,wt,d0=ax
    z,Y,c,stats=perp(p,s,k,ax)
    vals=c[:,:,2]*2
    qs=np.stack([quality(c[:,i],sparse) for i in range(3)],axis=1)
    center=np.linalg.norm(c[:,:,:2]-Y[:,None,:2],axis=2)
    qs/=1+(center/(.057 if sparse else .023))**3
    qs/=1+((vals-Y[:,None,2]*2)/(.054 if sparse else .025))**4
    # Avoid accepting three coincident fits to a compact branch cluster.
    spread=np.ptp(vals,axis=1)
    weights=(qs+.001)**1.3*np.array([.19,.45,.36] if sparse else [.34,.46,.20])
    obs=np.sum(vals*weights,axis=1)/weights.sum(1)
    qual=(qs@np.array([.23,.45,.32]))/(1+(spread/(.045 if sparse else .014))**1.6)
    qual/=1+((obs-d0*shape(z,H))/(.081 if sparse else .063))**4
    ok=(qual>.055)&(z<H*.78)
    if ok.any():
        d0=.22*d0+.78*med(obs[ok]/shape(z[ok],H),qual[ok])
    D,unc,nonmono,scale=taper(z,obs,qual,H,d0,sparse)
    return dict(z=z,Y=Y,c=c,stats=stats,qs=qs,obs=obs,qual=qual,D=D,unc=unc,nonmono=nonmono,scale=scale,
                idx=idx,wt=wt,aq=q,coarse=B,axis=X,db=d0,H=H,apex=s['apex'],apex_spread=s['apex_spread'],
                context=s['context'],N=s['N'],seed_z=s['z'])
