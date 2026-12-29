import io,laspy,numpy as np
from scipy.ndimage import gaussian_filter1d,median_filter
from ._metrics import source
from ._v4math import GRID
TRAIN=""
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
