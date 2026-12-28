"""Geometry using XYZ alone. The same transform is used for deployment."""
import numpy as np, io, zipfile, laspy
from scipy.ndimage import gaussian_filter1d as smooth, uniform_filter1d as avg, maximum_filter1d as mx, gaussian_filter
from common import Path, ids, batch, zip_path, train_prefix
def xyz(stream):
    pts=laspy.read(stream,laz_backend=laspy.LazBackend.Lazrs)
    return pts.xyz
def circles(p,prior,r0,init,rng):
    """Small slabs. Robust algebraic triples and soft inlier refinement."""
    if len(p)<10:return prior,r0,0.
    x,y=p.T
    if init:
        a=np.floor((p-p.min(0))/.04).astype(int)
        if a.max()>500: return prior,r0,0.
        h=np.zeros(a.max(0)+1)
        np.add.at(h,tuple(a.T),1)
        prior=(np.array(np.unravel_index(np.argmax(gaussian_filter(h,4.5)),h.shape))+.5)*.04+p.min(0)
    near=p[np.sum((p-prior)**2,1)<(.52 if init else min(.5,r0+.12))**2]
    if len(near)<10:return prior,r0,0.
    if len(near)>600: near=near[rng.choice(len(near),600,replace=False)]
    trials=450 if init else 64
    aa,b,c=near[rng.integers(len(near),size=(3,trials))]
    b=b-aa;c=c-aa
    det=2*(b[:,0]*c[:,1]-b[:,1]*c[:,0])
    good=abs(det)>1e-7
    b,c,aa,det=b[good],c[good],aa[good],det[good]
    v=((b*b).sum(1)[:,None]*c-(c*c).sum(1)[:,None]*b)/det[:,None]
    centers=np.vstack([prior,aa+v[:,::-1]*np.array([1,-1])])
    rs=np.r_[r0,np.linalg.norm(v,axis=1)]
    dist=np.linalg.norm(centers-prior,axis=1)
    ok=(dist<(.38 if init else .086)) & (rs>.009) & (rs<.42) & (abs(rs-r0)<(.42 if init else .048))
    centers,rs=centers[ok],rs[ok]
    if not len(rs):return prior,r0,0.
    dx=near[:,0]-centers[:,0,None];dy=near[:,1]-centers[:,1,None]
    err=abs(np.sqrt(dx*dx+dy*dy)-rs[:,None])
    score=np.maximum(0,1-err/.022).sum(1) + (err<.009).sum(1)
    if not init:
        score*=np.exp(-.5*((np.linalg.norm(centers-prior,axis=1)/.037)**2+((rs-r0)/.023)**2))
    j=np.argmax(score)
    center,r=centers[j],rs[j]
    for width in (.022,.013,.009):
        off=near-center
        d=np.sqrt((off**2).sum(1))+1e-9
        resid=d-r
        w=np.maximum(0,1-(resid/width)**2)**2
        A=np.column_stack((off/d[:,None],np.ones(len(w))))
        normal=(A.T*w)@A
        reg=0.3 if init else 3.
        delta=np.linalg.solve(normal+reg*np.eye(3),A.T@(w*resid))
        center=center+delta[:2];r=r+delta[2]
    support=np.linalg.eigvalsh(normal)[0]
    conf=min(1.,support/8.)*min(1.,w.sum()/40.)
    if init:conf=1.
    return prior+(center-prior)*conf,np.clip(r0+(r-r0)*conf,.012,.41),conf
def axis(p,n):
    rng=np.random.default_rng(1227)
    samples=np.arange(0,n+10,10)*.01
    # Index slabs once using binned integer heights.
    z=p[:,2]; ix=np.argsort(np.floor(z*100).astype(np.int32),kind='stable')
    s=p[ix];zz=s[:,2]; bins=np.floor(zz*100)
    def slab(h,w=.10):return s[np.searchsorted(bins,round(100*(h-w))):np.searchsorted(bins,round(100*(h+w))),:2]
    center=np.median(p[::50,:2],axis=0)
    start=min(13,len(samples)-1)
    c,r,q=circles(slab(samples[start],.38),center,.14,True,rng)
    out=np.zeros((len(samples),4));out[start]=[*c,r,q]
    for step in (1,-1):
        vel=np.zeros(2)
        for j in range(start+step,len(samples) if step==1 else -1,step):
            prev=out[j-step,:2]
            rr=out[j-step,2]
            prior=prev+vel
            h=samples[j]
            radius=max(.012,rr-step*r/max(samples[-1],1)*.075)
            pt,rhat,rel=circles(slab(h),prior,radius,False,rng)
            vel=.79*vel+.21*np.clip(pt-prev,-.016,.016)
            out[j]=[*pt,rhat,rel]
    out[:,:3]=smooth(out[:,:3],1.15,axis=0,mode='nearest')
    return np.array([np.interp(np.arange(n)*.01,samples,x) for x in out.T])
def transform(p,src):
    p=p[np.isfinite(p).all(1) & (p[:,2]>=0)]
    if not len(p): return None
    n=int(np.ceil(p[:,2].max()*100))+1
    xx,yy,rr,q=axis(p,n)
    z=p[:,2]; zi=np.rint(z*100).astype(int)
    x=p[:,0]-xx[zi];y=p[:,1]-yy[zi]; d=np.hypot(x,y); dr=d-rr[zi]
    ang=np.floor(np.arctan2(y,x)*(8/np.pi)).astype(int)%16
    def cnt(idx,mask=None,weights=None):
        if mask is not None:
            idx=idx[mask]
            if weights is not None:weights=weights[mask]
        return np.bincount(idx,weights=weights,minlength=n)[:n].astype('f')
    # 16 azimuth sectors, metric shell distances relative to the tracked surface.
    shell=np.searchsorted([-.014,-.005,.005,.012,.026,.054,.108,.21,.38,.68],dr)
    H=np.bincount((shell*16+ang)*n+zi,minlength=11*16*n).reshape(11,16,n).astype('f')
    log=np.log1p
    base=[np.full(n,src=='SE'),np.full(n,n/3000),np.arange(n)/n,np.arange(n)/2000,rr*7,q]
    angF=[]
    for h in [*H,H[1:4].sum(0),H[4:8].sum(0),H[5:10].sum(0),H.sum(0)]:
        a=h.sum(0);u=log(a)
        angF.append(log(h))
        win=avg(h,5,axis=-1)*5
        base.extend([u,log(win.max(0)),log(np.maximum(0,win).sum(0)),(win>.5).mean(0),log(a)-log(np.maximum(0,avg(a,41)))])
    # Co-presence of near and distant branch points at the same azimuth.
    bands=[H[3:5].sum(0),H[5:7].sum(0),H[7:9].sum(0),H[9]]
    for i,(a,b) in enumerate(zip(bands,bands[1:])):
        c=np.minimum(log(np.maximum(0,avg(a,5)*5)),log(np.maximum(0,mx(avg(b,5)*5,9+i*6))))
        angF.append(c)
        base.extend([c.sum(0)/4,c.max(0),np.sort(c,axis=0)[-3]])
    # Radial continuation votes for putative take-off heights, several slopes.
    good=(dr>.012)&(dr<.36)
    for slope in (-.8,-.4,-.18,0.,.18,.4,.8,1.3):
        ii=np.rint(100*(z[good]-slope*dr[good])).astype(int)
        base.append(log(cnt(ii,(ii>=0)&(ii<n))))
    # Bark texture and small stumps.
    for a,b in ((-.012,.012),(.005,.05),(.01,.16)):
        mask=(dr>a)&(dr<b)
        w=cnt(zi,mask)
        m=cnt(zi,mask,dr)/(w+.01)
        base.extend([100*m,100*np.sqrt(np.maximum(0,cnt(zi,mask,dr**2)/(w+.01)-m*m))])
    ax=np.stack(base).astype('f')
    sec=np.stack(angF).astype('f')
    # Local and broader contrasts for the per-grid classifier.
    b=ax[[*range(6,81,5),*range(81,90),*range(90,98)]]
    loc=np.concatenate([ax,avg(b,9),avg(b,25),avg(b,71),avg(b,7)-avg(b,41),
                        np.roll(avg(b,9),6,axis=1),np.roll(avg(b,9),-6,axis=1)])
    loc[-2*len(b):-len(b),:6]=0;loc[-len(b):,-6:]=0
    assert np.isfinite(loc).all() and np.isfinite(sec).all()
    return dict(x=ax,b=loc.astype('f'),a=sec.astype('f'),z=np.arange(n,dtype='f8')*.01,axis=np.stack([xx,yy,rr,q]))
def generate(k):
    from metrics import source
    file=Path('feat')/(k+'.npz')
    if file.exists():return 'cached'
    with zipfile.ZipFile(zip_path) as ar:
        p=xyz(io.BytesIO(ar.read(train_prefix+'laz/'+k+'.laz')))
    feat=transform(p,source(k))
    if feat is None:
        np.savez(file,z=np.array([])); return 'empty'
    tmp=file.with_suffix('.tmp.npz')
    np.savez(tmp,**feat);tmp.replace(file)
    return len(p),feat['x'].shape,feat['b'].shape,np.round(feat['axis'][2:,::500],3).tolist()
if __name__=='__main__':
    Path('feat').mkdir(exist_ok=True)
    batch(generate,ids)
