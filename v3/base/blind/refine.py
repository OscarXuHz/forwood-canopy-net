"""Second, independently regularized tracking. No labels needed."""
from .geometry import ZIP, TRAIN, source, ids, fit
import os, io, zipfile, time, resource
import numpy as np
import laspy
from scipy.ndimage import gaussian_filter1d

def taper(z,H):
    t=np.clip((H-z)/(H-1.3),0,1.3)
    return (t**.63)*(1-.30*(1-t)**6)+.095*(np.exp(-(z-.6)/1.15)-.544*t)
def newtrack(k,z,m):
    H=m[0,16]
    no=source(k)=='NO'
    rng=np.random.default_rng(901)
    a=laspy.read(io.BytesIO(z.read(TRAIN+'laz/'+k+'.laz')),laz_backend=laspy.LazBackend.Lazrs)
    full=np.asarray(a.z)
    if no and np.sum(a.classification==4)>100: keep=np.asarray(a.classification)==4
    elif hasattr(a,'PredSemantic') and np.sum(a.PredSemantic==2)>100: keep=np.asarray(a.PredSemantic)==2
    else: keep=slice(None)
    x=np.column_stack((np.asarray(a.x)[keep],np.asarray(a.y)[keep],full[keep],np.asarray(a.intensity)[keep]))
    # Horizontal extent and height distribution of returns.
    canopy=np.histogram(full,np.arange(0,H+1,.25))[0]
    del full,a
    x=x[np.argsort(x[:,2])]
    hh=m[:,0]
    prior=taper(hh,H).clip(.025,1.2)
    r=m[:,3].copy()
    base=np.median(r[3:9]/prior[3:9])
    mid=np.median(r[10:20]/prior[10:20])
    size=(.65*base+.35*mid if no else .35*base+.65*mid)
    if no:size=max(.06,size-.018)
    # Regularize towards an analytic taper, trust a measured arc near the base.
    anchor=size*prior
    xy=gaussian_filter1d(m[:,1:3],2,axis=0)
    v=np.zeros(2)
    width=.038 if no else (.012 if source(k)=='SE' else .010)
    half=.92 if no else .19
    out=[]
    for i,h in enumerate(hh):
        if i<6:
            pos=xy[i]
            rad=r[i] if not no else anchor[i]
            v=(xy[i+3]-xy[max(i-3,0)])/(hh[i+3]-hh[max(i-3,0)])
        else:
            rad=max(.004,rad+anchor[i]-anchor[i-1])
            rad+=((.22 if no else .046)+.12*(h/H)**4)*(anchor[i]-rad)
            pos=pos+.25*v
        j,l=np.searchsorted(x[:,2],[h-half,h+half])
        s=x[j:l]
        if len(s)>22000:s=s[rng.choice(len(s),22000,replace=False)]
        y=s[:,:2]-(s[:,2,None]-h)*v
        dist=np.linalg.norm(y-pos,axis=1)
        near=(dist<rad+(.122 if no else .056))
        y=y[near];inten=s[near,3]
        n=len(y)
        if n>1300:
            pick=rng.choice(n,1300,replace=False)
            y=y[pick];inten=inten[pick]
        seed=np.r_[pos,rad]
        p=seed.copy();c=f=sd=0
        quant=np.zeros(5);intdif=0
        if len(y)>9:
            if not no:
                p,st=fit(y,seed,width,rng)
                c,f,_,sd=st[:4]
            else:
                # Find the inner edge of diffuse returns with asymmetric weights.
                for _ in range(9):
                    delta=y-p[:2]
                    norm=np.linalg.norm(delta,axis=1)+1.e-9
                    err=norm-p[2]
                    w=1/(1+(err/.06)**2)**1.5
                    w[err>0]*=.38
                    A=np.column_stack((delta/norm[:,None],np.ones(len(y))))
                    B=A.T*w
                    L=w.sum()*np.diag([.043,.043,.03])
                    p+=np.linalg.solve(B@A+L,B@err+L@(seed-p))
                    p[2]=max(.006,p[2])
                hist=np.histogram(np.arctan2(*delta.T),bins=16,range=(-np.pi,np.pi),weights=w)[0]
                c=np.sqrt(hist).sum()**2/(16*hist.sum()+1.e-8)
                f=(abs(err)<.05).mean()
                sd=np.sqrt(w@(err**2)/w.sum())
            residual=np.linalg.norm(y-p[:2],axis=1)-p[2]
            quant=np.percentile(residual,[5,15,30,50,80])
            intdif=np.median(inten)/(1+np.mean(inten))
        quality=min(1,c*(1.6 if no else 1.8))*min(1,n/(40 if no else 70))*min(1,f*2)
        dif=p[:2]-pos
        gain=quality*min(1,.032/(1.e-8+np.linalg.norm(dif)))
        pos=pos+gain*dif
        v=np.clip(v*.96+.19*gain*dif/.25,-.15,.15)
        rad+=quality*np.clip(p[2]-rad,-.009,.007)
        lim=(.018 if no else .010)+.13*anchor[i]
        rad=np.clip(rad,max(.004,anchor[i]-lim),anchor[i]+lim)
        out.append([2*p[2],2*rad,2*anchor[i],c,f,n,sd,*quant,intdif,*pos,np.linalg.norm(v),canopy[min(int(h*4),len(canopy)-1)]])
    return np.column_stack([m,out])
