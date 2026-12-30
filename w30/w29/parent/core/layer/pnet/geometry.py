"""Label-free, within-tree bark tracking and spoke voting. All spatial units are metres."""
import numpy as np
from .common import grid,seed

def smooth(a,r):
    a=np.asarray(a,dtype=np.float64)
    ix=np.arange(len(a))
    hi=np.minimum(ix+r+1,len(a))
    lo=np.maximum(ix-r,0)
    c=np.concatenate([np.zeros_like(a[:1]),a]).cumsum(0)
    return (c[hi]-c[lo])/(hi-lo).reshape((-1,)+(1,)*(a.ndim-1))
def dense(a,w):
    q=np.floor((a-np.median(a,0))/w).astype(np.int64)
    _,j,c=np.unique(q[:,0]*1000003+q[:,1],return_inverse=True,return_counts=True)
    return a[j==c.argmax()].mean(0)
def circles(a,rguess,rng):
    # Hypothesize circles from local triples as well as triples over the entire slice.
    if len(a)>600: a=a[rng.choice(len(a),600,replace=False)]
    if not len(a): return None
    c=dense(a,.23)
    near=a[np.sum((a-c)**2,axis=1)<.53**2]
    near=near if len(near)>4 else a
    avg=np.median(near,axis=0)
    rr=np.clip(np.median(np.linalg.norm(near-avg,axis=1)),.019,.39)
    base=np.array([[*avg,rr],[*avg,rguess],[*c,rguess],[*c,.025]])
    triples=np.concatenate([b[rng.integers(0,len(b),size=(k,3))] for k,b in [(144,near),(112,a)]])
    u=triples[:,0]
    v,w=triples[:,1]-u,triples[:,2]-u
    det=v[:,0]*w[:,1]-v[:,1]*w[:,0]
    ok=np.abs(det)>.00007
    v,w,det=v[ok],w[ok],det[ok]
    b=(v**2).sum(1)*.5
    d=(w**2).sum(1)*.5
    off=np.stack(((w[:,1]*b-v[:,1]*d)/det,(v[:,0]*d-w[:,0]*b)/det),1)
    rad=np.linalg.norm(off,axis=1)
    good=(rad>=.011)&(rad<=.56)
    hyp=np.concatenate([base,np.c_[u[ok]+off,rad][good]])
    dx=a[None,:,0]-hyp[:,None,0]
    dy=a[None,:,1]-hyp[:,None,1]
    dev=np.sqrt(dx*dx+dy*dy)-hyp[:,None,2]
    w=np.exp(-.5*(dev/.016)**2)
    inside=(dev<-.025).sum(1)
    # Support and angular balance of points close to the fitted surface.
    div=1.-np.hypot((dx*w).sum(1),(dy*w).sum(1))/(.0001+(np.sqrt(dx*dx+dy*dy)*w).sum(1))
    score=np.log1p(w.sum(1))+.7*div-1.7*inside/len(a)-.28*np.abs(np.log(hyp[:,2]/rguess))
    score*=min(1.,len(a)/16)
    ind=np.argsort(-score)
    _,ix=np.unique(np.round(hyp[ind]/[.04,.04,.025]),axis=0,return_index=True)
    take=ind[np.sort(ix)[:16]]
    return hyp[take],score[take],a
def tracker(x,y,z,n,tree):
    rng=np.random.default_rng(seed('circle/'+tree))
    step=.24
    zc=np.arange(.12,n/100+.12,step)
    if not len(zc): zc=np.array([.12])
    idx=np.argsort(z,kind='stable')
    zs=z[idx]
    ab=np.c_[x[idx],y[idx]]
    bounds=np.searchsorted(zs,np.c_[zc-.16,zc+.16])
    prior=np.maximum(.018,.145*np.maximum(0,1-zc/max(1,n/100))**.7)
    track=[]
    for j,(l,h) in enumerate(bounds):
        info=circles(ab[l:h],prior[j],rng)
        if info is None: continue
        cand,vis,a=info
        if track:
            j0,prev,_,acc,_=track[-1]
            gap=j-j0
            if j>1:
                # Allow an unsupported continuation when the stem is hidden.
                ghost=prev[acc.argmax()].copy()
                ghost[2]=max(.012,ghost[2]-.001*gap)
                cand=np.vstack((cand,ghost))
                vis=np.r_[vis,max(0.,vis.max()-1.5)]
            delta=cand[:,None,:]-prev[None,:,:]
            horiz=np.linalg.norm(delta[:,:,:2],axis=2)
            dr=delta[:,:,2]
            trans=acc[None,:]-np.minimum(11,(horiz/(.064*gap))**1.35+abs(dr)/(.026*gap)+np.maximum(dr,0)/(.025*gap))
            back=trans.argmax(1)
            vis+=trans.max(1)
        else: back=np.zeros(len(cand),int)
        track.append((j,cand,back,vis,a))
    if not track:
        return np.tile([np.median(x),np.median(y),.1],(n,1))
    ids=np.array([r[0] for r in track])
    path=np.empty((len(ids),3))
    k=track[-1][3].argmax()
    for u in range(len(track)-1,-1,-1):
        j,cand,back,_,a=track[u]
        path[u]=cand[k]
        k=back[k]
    # Refine a smooth trajectory by iteratively reweighting near-surface returns.
    curve=np.stack([np.interp(zc,zc[ids],v) for v in path.T],1)
    for tol in (.045,.030,.019):
        fit=curve.copy()
        for j,_,_,_,a in track:
            d=a-curve[j,:2]
            r=np.maximum(.0001,np.linalg.norm(d,axis=1))
            err=r-curve[j,2]
            mask=abs(err)<2.8*tol
            if mask.sum()<6: continue
            design=np.c_[d[mask]/r[mask,None],np.ones(mask.sum())]
            e=err[mask]
            w=np.exp(-.5*(e/tol)**2)
            lhs=design.T*w
            move=np.linalg.solve(lhs@design+np.diag([1.5,1.5,2.5]),lhs@e)
            fit[j]+=np.clip(move,-.022,.022)
        curve=.52*fit+.48*smooth(fit,1)
        curve[:,2]=np.clip(curve[:,2],.01,.55)
    return np.stack([np.interp(np.arange(n)/100,zc,v) for v in curve.T],1)

def votes(ang,dr,z,n):
    # For each putative inclination, project radial shells onto bark, using two
    # adjacent angular sectors per ray and a 5 cm vertical aperture.
    ns=24
    view=np.floor((ang+np.pi)*(ns/(2*np.pi))).astype(int)%ns
    inside=(dr>=.014)&(dr<.46)
    d=dr[inside]
    view=view[inside]
    zz=z[inside]
    ring=np.searchsorted([.055,.13,.265],d)
    def pool(v):
        # Wrap angular support, summarize concentration and separated rays.
        v=np.minimum(9.,v)
        peak=(v>=np.roll(v,1,axis=1))&(v>np.roll(v,-1,axis=1))
        mx=v.max(axis=1)
        mass=v.sum(1)
        second=np.partition(v*peak,-2,axis=1)[:,-2]
        opposite=np.sqrt(v*np.roll(v,12,axis=1)).max(1)
        return [mx,mass,second,(v*peak).sum(1),opposite,mass/(.2+mx)]
    coherent=[]
    branches=[]
    near=[]
    levels=[]
    for slope in (-.75,-.36,-.12,.08,.30,.60,1.05):
        j=np.rint((zz-slope*d)*100).astype(int)
        valid=(j>=0)&(j<n)
        ix=(j[valid]*ns+view[valid])*4+ring[valid]
        counts=np.bincount(ix,minlength=n*ns*4).reshape(n,ns,4)
        counts=smooth(counts,2)*5
        counts+=.55*(np.roll(counts,1,axis=1)+np.roll(counts,-1,axis=1))
        a,b,c,e=np.moveaxis(np.log1p(counts),2,0)
        # Short stub, longer branch, continuity over multiple shells.
        near.append(np.sqrt(a*b))
        branches.append(np.sqrt((.38*a+b)*(.75*c+.25*e)))
        coherent.append(np.minimum(np.minimum(a+.16*b,b+.16*a),c+.45*e))
        levels.append((.55*near[-1]+.45*branches[-1]).max(1))
    features=list(levels)
    for arr in (near,branches,coherent):
        mx=np.maximum.reduce(arr)
        features.extend(pool(mx))
        features.extend([mx.mean(1)-np.mean(arr,axis=(0,2)),np.std(mx,axis=1)])
    s=np.maximum.reduce(branches)+np.maximum.reduce(near)
    for shift in (3,5,7,9):
        features.append(np.sqrt(s*np.roll(s,shift,axis=1)).max(1))
    return np.stack(features,1)

def features(xyz,tree,source):
    xyz=np.asarray(xyz,dtype=np.float64)
    assert len(xyz)>0 and xyz.ndim==2 and xyz.shape[1]==3 and np.isfinite(xyz).all()
    x,y,z=xyz.T
    g=grid(z)
    n=len(g)
    assert 0<n<30000
    ix=np.clip(np.rint(100*z).astype(int),0,n-1)
    x=x-np.median(x)
    y=y-np.median(y)
    stem=tracker(x,y,z,n,tree)
    dx=x-stem[ix,0]
    dy=y-stem[ix,1]
    dr=np.hypot(dx,dy)-stem[ix,2]
    use=z>=0
    bins=np.searchsorted([-.022,-.009,.009,.018,.035,.065,.12,.23,.46,.92],dr)
    shells=np.bincount((ix*11+bins)[use],minlength=n*11).reshape(n,11)
    counts=shells.sum(1)
    base=[np.full(n,source=='SE'),g,g/g[-1] if n>1 else g,np.full(n,g[-1]),np.log1p(counts)]
    for r in (2,6,25):
        base.append(np.log1p(smooth(counts,r)))
    base.extend([base[5]-base[7],base[6]-base[7]])
    c=np.stack(base,1)
    extra=np.stack([stem[:,2],np.linalg.norm(stem[:,:2]-smooth(stem[:,:2],20),axis=1),
                    stem[:,2]-smooth(stem[:,2],25)],1)
    hist=np.c_[shells,shells[:,3:7].sum(1),shells[:,4:].sum(1)]
    radial=[extra,np.log1p(hist),np.log1p(smooth(hist,2)),np.log1p(smooth(hist,12)),
            np.log1p(smooth(hist,2))-np.log1p(smooth(hist,36)),
            smooth(hist,3)/(1+smooth(counts,3)[:,None])]
    r=np.column_stack([c,*radial])
    v=votes(np.arctan2(dy[use],dx[use]),dr[use],z[use],n)
    full=np.column_stack([r,v,v-smooth(v,17),smooth(v,2)-smooth(v,44)])
    assert np.isfinite(full).all()
    return full.astype(np.float32),[c.shape[1],r.shape[1],full.shape[1]]
