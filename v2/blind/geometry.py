"""Geometric measurements from train point clouds. Does not access any CSV."""
import os, io, zipfile, time, pathlib, resource
import numpy as np
import laspy

ZIP=pathlib.Path.home()/'forwood_2026/ST_WhorlDetection_StemEstimation_v2.zip'
TRAIN='ST_WhorlDetection_StemEstimation/train/'
def source(k):
    return 'FI' if k.isdigit() else 'NO' if k.startswith('plot') else 'SE'
def ids(z):
    return sorted(n.split('/')[-1][:-4] for n in z.namelist()
                  if n.startswith(TRAIN+'laz/') and n.endswith('.laz'))
def proposals(x,rng,n):
    a,b,c=x[rng.integers(len(x),size=(3,n))]
    u,v=b-a,c-a
    den=2*(u[:,0]*v[:,1]-u[:,1]*v[:,0])
    u2=(u*u).sum(1);v2=(v*v).sum(1)
    delta=np.stack((u2*v[:,1]-v2*u[:,1],v2*u[:,0]-u2*v[:,0]),1)/np.where(abs(den)<1e-7,1,den)[:,None]
    return np.column_stack((a+delta,np.linalg.norm(delta,axis=1)))
def fit(x,seed,width,rng):
    # Score triples using a capped vote per azimuth, reducing scan-density bias.
    start=seed is None
    q=proposals(x,rng,480 if start else 72)
    if start:
        q=q[(q[:,2]>.043)&(q[:,2]<.39)]
        if not len(q):q=np.array([[*np.median(x,axis=0),.12]])
    else:
        q=q[(abs(q[:,2]-seed[2])<1.7*width+.008)&(np.linalg.norm(q[:,:2]-seed[:2],axis=1)<.08)]
        q=np.vstack((seed,q))
    sub=x if len(x)<400 else x[rng.choice(len(x),400,replace=False)]
    dx=sub[:,0]-q[:,0,None];dy=sub[:,1]-q[:,1,None]
    dev=np.sqrt(dx*dx+dy*dy)-q[:,2,None]
    bins=((np.arctan2(dy,dx)+np.pi)*(12/(2*np.pi))).astype(int)%12
    w=np.maximum(0,1-(dev/(width*1.55))**2)
    hist=np.bincount((bins+12*np.arange(len(q))[:,None]).ravel(),weights=w.ravel(),minlength=12*len(q)).reshape(-1,12)
    score=np.sqrt(hist).sum(1)
    if not start:
        score/=1+.12*((q[:,2]-seed[2])/(.005+width*.65))**2+.1*np.sum((q[:,:2]-seed[:2])**2,1)/.03**2
    p=q[score.argmax()].copy()
    for i in range(6):
        d=x-p[:2];r=np.sqrt((d*d).sum(1))+1e-9
        e=r-p[2]
        w=1/(1+(e/(width*(1.65 if i<2 else 1.05)))**2)**2
        bins=((np.arctan2(d[:,1],d[:,0])+np.pi)*(16/(2*np.pi))).astype(int)%16
        hist=np.bincount(bins,weights=w,minlength=16)
        w/=np.sqrt(hist[bins]+.05*hist.mean()+.01)
        A=np.column_stack((d/r[:,None],np.ones(len(r))))
        B=A.T*w
        lam=np.diag([.002,.002,.002])*w.sum()+np.eye(3)*1e-7
        b=B@e
        if not start:
            L=np.diag([.011,.011,.036] if width<.02 else [.025,.025,.09])*w.sum()
            lam+=L
            b+=L@(seed-p)
        p+=np.linalg.solve(B@A+lam,b)
        p[2]=np.clip(p[2],.004,.42)
    inl=abs(e)<width*1.55
    coverage=(np.sqrt(hist).sum()**2)/(16*hist.sum()+1e-8)
    stats=[coverage,inl.mean(),inl.sum(),np.sqrt((e**2@w)/(w.sum()+1.e-9)),*np.percentile(e,[10,30,50,70,90])]
    return p,stats
def measure(z,k):
    a=laspy.read(io.BytesIO(z.read(TRAIN+'laz/'+k+'.laz')),laz_backend=laspy.LazBackend.Lazrs)
    no=source(k)=='NO'; sem=hasattr(a,'PredSemantic')
    rng=np.random.default_rng(433)
    hmax=float(a.z.max())
    if no and np.sum(a.classification==4)>100: keep=np.asarray(a.classification)==4
    elif sem and np.sum(a.PredSemantic==2)>100: keep=np.asarray(a.PredSemantic)==2
    else: keep=slice(None)
    cloud=np.stack([np.asarray(getattr(a,f)[keep]) for f in 'xyz'],1)
    del a
    cloud=cloud[cloud[:,2].argsort()]
    heights=cloud[:,2]
    width=.038 if no else (.013 if source(k)=='SE' else .010)
    half=.68 if no else .165
    def slab(h,seed,slope):
        l,r=np.searchsorted(heights,[h-half,h+half])
        s=cloud[l:r]
        if len(s)>18000:s=s[rng.choice(len(s),18000,replace=False)]
        x=s[:,:2]-(s[:,2,None]-h)*slope
        if seed is not None:
            x=x[np.sum((x-seed[:2])**2,1)<(seed[2]+(.14 if no else .075))**2]
        count=len(x)
        if count<9:
            if seed is None:raise ValueError(k)
            return seed,[0.]*9,count
        if count>1500:x=x[rng.choice(count,1500,replace=False)]
        p,stats=fit(x,seed,width,rng)
        return p,stats,count
    b,bst,bc=slab(1.3,None,np.zeros(2))
    rows=[[1.3,*b,*bst,bc,0,0]]
    for direction in [1,-1]:
        last=b.copy(); v=np.zeros(2)
        for h in np.arange(1.3+direction*.25,hmax+.25 if direction>0 else .15,direction*.25):
            seed=last.copy()
            seed[:2]+=v*direction*.25
            seed[2]=max(.005,last[2]-direction*.25*min(.016,max(.003,last[2]*.68/max(1,hmax-h))))
            p,stats,count=slab(h,seed,v)
            delta=p-seed
            conf=min(1,stats[0]*2.8)*min(1,stats[2]/18)
            dc=conf*min(1,.034/(np.linalg.norm(delta[:2])+1e-7))
            dr=conf*min(1,(.010 if no else .006)/(abs(delta[2])+1e-7))
            rows.append([h,*p,*stats,count,dc,dr])
            last=seed+delta*np.array([dc,dc,dr*(.58 if no else 1)])
            v=np.clip(v*.92+.20*dc*delta[:2]*direction/.25,-.13,.13)
    return np.array(sorted(rows)),hmax,sem
