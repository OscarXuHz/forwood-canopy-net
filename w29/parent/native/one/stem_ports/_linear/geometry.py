"""Label-free stem extraction. All choices here are local to one cloud."""
import io
import numpy as np
import laspy
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import coo_matrix, diags, eye, bmat
from scipy.sparse.linalg import spsolve
from .._metrics import source
from .seed import sub_seed

def load_xyz(stream):
    # Serial LAZ decoding; no use of semantic, return or classification fields.
    if isinstance(stream,bytes): stream=io.BytesIO(stream)
    las=laspy.read(stream,laz_backend=laspy.LazBackend.Lazrs)
    xyz=las.xyz
    assert xyz.ndim==2 and xyz.shape[1]==3 and np.isfinite(xyz).all()
    return xyz

def norm(x):
    return np.sqrt((x*x).sum(axis=-1))

def sample(a,n,rng):
    return a if len(a)<=n else a[rng.choice(len(a),n,replace=False)]

def interval(p,l,h):
    i,j=np.searchsorted(p[:,2],(l,h))
    return p[i:j]

def naive(p,z,rng):
    """Independent 20 cm slabs. Fixed trimming and no borrowing for a fit."""
    out=np.full(len(z),np.nan)
    for i,h in enumerate(z):
        x=sample(interval(p,h-.10,h+.10)[:,:2],1500,rng)
        if len(x)<7: continue
        x=x-np.median(x,axis=0)
        d=norm(x)
        q=x[d<=min(.39,np.quantile(d,.85))]
        if len(q)<6: continue
        a=np.column_stack((2*q,np.ones(len(q))))
        sol,_,rank,_=np.linalg.lstsq(a,(q*q).sum(axis=1),rcond=None)
        if rank==3:
            out[i]=np.clip(2*np.sqrt(max(0,sol[2]+sol[0]**2+sol[1]**2)),.005,.85)
    out[-1]=0.
    ok=np.isfinite(out)
    return np.interp(z,z[ok],out[ok])

def anchor(p,top,rng,no):
    """Generate lower-stem seeds with random triples and angularly saturated votes."""
    band=interval(p,.61 if no else .97,2.03 if no else 1.64)[:,:2]
    if len(band)<18: band=interval(p,.38,2.75)[:,:2]
    if len(band)<8: band=p[:200,:2]
    canopy=np.median(sample(interval(p,top*.57,top+1),10000,rng)[:,:2],axis=0)
    tip=np.median(sample(interval(p,top-min(1.15,.055*top),top+1),3500,rng)[:,:2],axis=0)
    x=sample(band,1200,rng)
    a,b,c=x[rng.integers(0,len(x),size=(3,5200 if no else 2100))]
    u,v=b-a,c-a
    det=u[:,0]*v[:,1]-u[:,1]*v[:,0]
    U,V=(u*u).sum(axis=1),(v*v).sum(axis=1)
    with np.errstate(divide='ignore',invalid='ignore'):
        step=np.column_stack((U*v[:,1]-V*u[:,1],V*u[:,0]-U*v[:,0]))/(2*det[:,None])
    rad=norm(step)
    ok=(rad>.034)&(rad<.43)&(np.abs(det)>.00025)
    seeds=np.column_stack((a[ok]+step[ok],rad[ok]))
    scale=.038 if no else .014
    broad=np.clip(.0051*top,.05,.22)
    best=-1.
    result=np.r_[np.median(x,axis=0),broad]
    for j in range(0,len(seeds),192):
        q=seeds[j:j+192]
        u=x[None,:,0]-q[:,None,0]
        v=x[None,:,1]-q[:,None,1]
        er=np.sqrt(u*u+v*v)-q[:,2,None]
        w=1/(1+(er/scale)**2)**2
        binid=np.floor((np.arctan2(v,u)+np.pi)*(15.99999/(2*np.pi))).astype(int)
        hist=np.bincount((binid+np.arange(len(q))[:,None]*16).ravel(),weights=w.ravel(),minlength=16*len(q)).reshape(-1,16)
        votes=np.sum(np.log1p(hist/(1+len(x)/120.)),axis=1)
        # The crown centre helps reject a neighbouring cylinder in multi-stem clutter.
        dist=norm(q[:,:2]-(canopy*.60+tip*.4))
        votes*=np.exp(-.21*np.minimum(dist,3.)**2-.22*np.log(q[:,2]/broad)**2)
        i=np.argmax(votes)
        if votes[i]>best: best,result=votes[i],q[i].copy()
    return result,tip,canopy

def shape(z,h):
    def f(t):
        s=np.clip(t/h,0,1)
        return (1-s)**.80*(1+.155*np.sin(np.pi*s)**2)*(1+.235*np.exp(-t/.65))
    return f(z)/f(1.3)

def azimuth(dx,dy,bins):
    return ((np.arctan2(dy,dx)+np.pi)*((bins-1.e-6)/(2*np.pi))).astype(int)

def coarse(p,h,seed,tip,rng,no):
    """Continuation to initialise the nonlinear solve, with a weak tip attraction."""
    zz=np.arange(.5,h+.41,.4)
    zb=2
    path=np.zeros((len(zz),3))
    trend=seed[2]*shape(zz,h)
    for step in (1,-1):
        vel=np.zeros(2)
        for k in (range(zb,len(zz)) if step==1 else range(zb-1,-1,-1)):
            z=zz[k]
            if k==zb:
                prior=seed.copy()
            else:
                prev=path[k-step]
                goal=np.clip((tip-prev[:2])/max(h-z+.4,1.),-.12,.12)
                xy=prev[:2]+step*.4*(.90*vel+.10*goal)
                radius=trend[k]+(prev[2]-trend[k-step])*.92
                prior=np.r_[xy,max(.006,radius)]
            cut=.56 if no else .276
            slab=interval(p,z-cut,z+cut)
            near=slab[(np.abs(slab[:,0]-prior[0])<prior[2]+.18)&(np.abs(slab[:,1]-prior[1])<prior[2]+.18)]
            a=sample(near,740,rng)
            cur=prior.copy()
            if len(a)>=6:
                xy=a[:,:2]-(a[:,2,None]-z)*vel
                for scale in ((.106,.078,.062,.054,.05) if no else (.047,.03,.022,.016,.013)):
                    off=xy-cur[:2]
                    dist=np.maximum(norm(off),1e-7)
                    err=dist-cur[2]
                    w=1/(1+(err/scale)**2)**2
                    sector=azimuth(off[:,0],off[:,1],16)
                    v=np.bincount(sector,w,minlength=16)
                    w/=16*(v[sector]+(1.55 if no else 2.8))
                    A=np.column_stack((off/dist[:,None],np.ones(len(off))))
                    # Penalise spuriously inflating the stem to fit a branch ring.
                    wc=.105 if no else .028
                    wr=(.53 if no else .19)*(1+2.0*(z/h)**4)
                    reg=np.array([wc,wc,wr])*(.22 if k==zb else 1.)
                    change=np.linalg.solve((A.T*w)@A+np.diag(reg),A.T@(w*err)+reg*(prior-cur))
                    cur+=change
                    cur[2]=max(.005,cur[2])
            if k!=zb:
                limit=(.021 if no else .013)+.09*trend[k]
                cur[2]=np.clip(cur[2],max(.004,trend[k]-limit),trend[k]+limit)
                cur[2]=min(cur[2],prev[2]+(.003 if step==1 else .05))
                measured=(cur[:2]-prev[:2])*(step/.4)
                vel=np.clip(.60*vel+.4*measured,-.13,.13)
            path[k]=cur
            if k==zb: trend=cur[2]*shape(zz,h)
    return zz,path

def fit_points(p,z,start,rng,no):
    blocks=[]
    for i,zi in enumerate(z):
        a=interval(p,zi-.1,zi+.1)
        r=start[i,2]+(.21 if no else .115)
        local=a[(a[:,0]-start[i,0])**2+(a[:,1]-start[i,1])**2<r*r]
        blocks.append(sample(local,850 if not no else 600,rng))
    return np.vstack(blocks)

def reliability(x,y,er,k,n,scale,no):
    # Sectors enter with diminishing returns. No single viewing direction
    # can create an essentially certain circle on the occluded side.
    m=20
    cell=m*k+azimuth(x,y,m)
    w=1/(1+(er/scale)**2)**2
    hist=np.bincount(cell,w,minlength=m*n)
    lim=1.4 if no else 3.4
    weights=w/(m*(hist[cell]+lim))
    quality=np.bincount(k,weights,minlength=n)
    return weights,quality

def joint(pts,z,start,h,no):
    """Gauss-Newton on axis, global taper coefficients and local deviations."""
    n=len(z)
    q=(pts[:,2]-z[0])/.2
    binz=np.clip(np.rint(q).astype(int),0,n-1)
    left=np.clip(np.floor(q).astype(int),0,n-2)
    frac=q-left
    split=np.column_stack((1-frac,frac))
    ii=np.arange(len(q))
    Jrow=np.repeat(ii,6)
    Jcol=np.column_stack([left,left+1,left+n,left+n+1,left+2*n,left+2*n+1]).ravel()
    # Radius r = prior + B beta + delta. Optimise r and beta together,
    # penalising delta = r - prior - B beta and its first/second differences.
    t=np.clip(z/h,0,1)
    f=shape(z,h)
    ref=max(.032,start[5,2])*f
    B=np.array([f,f*2.8*t,f*5*t*(t-.48),np.exp(-z/.75)]).T
    I=eye(n,format='csr')
    d1=(I[1:]-I[:-1]).tocsr()
    d2=(d1[1:]-d1[:-1]).tocsr()
    def gram(a,w):
        return a.T@(diags(np.broadcast_to(w,(a.shape[0],)))@a)
    if no:
        ax=(.012*I+gram(d1,.22)+gram(d2,96.))
        w0=.22+.50*t**3
        w1,w2=26.,80.
        wb=np.array([1.1,2.1,3.,3.2])
    else:
        ax=(.0012*I+gram(d1,.019)+gram(d2,4.2))
        w0=.012+.066*t**4
        w1,w2=1.5,6.0
        wb=np.array([.10,.16,.28,.21])
    R=diags(w0)+gram(d1,w1)+gram(d2,w2)
    cross=-(R@B)
    # Axial smoothness applies in world coordinates. Only weak zeroth order
    # anchoring uses the initialised track, including across wide return gaps.
    P=bmat([[ax,None,None,None],[None,ax,None,None],[None,None,R,coo_matrix(cross)],
            [None,None,coo_matrix(cross.T),coo_matrix(B.T@(-cross)+np.diag(wb))]],format='csr')
    rhs=np.r_[start[:,0]*(.012 if no else .0012),start[:,1]*(.012 if no else .0012),R@ref,cross.T@ref]
    endw=np.zeros(n)
    endw[z>=h-.08]=3 if no else 1
    P=P+diags(np.r_[np.zeros(2*n),endw,np.zeros(B.shape[1])])
    state=np.r_[start.T.ravel(),np.zeros(B.shape[1])]
    def residuals():
        X,Y,R0=state[:3*n].reshape(3,n)
        def interp(v): return v[left]+frac*(v[left+1]-v[left])
        x=pts[:,0]-interp(X)
        y=pts[:,1]-interp(Y)
        tx,ty=interp(np.gradient(X,.2)),interp(np.gradient(Y,.2))
        proj=(x*tx+y*ty)/(1+tx*tx+ty*ty)
        dist=np.sqrt(np.maximum(x*x+y*y-proj*(x*tx+y*ty),1.e-12))
        return x,y,dist-interp(R0),(x-proj*tx)/dist,(y-proj*ty)/dist
    scales=[.108,.085,.071,.062,.057,.053,.051,.050,.050,.050] if no else [.040,.029,.021,.017,.014,.012,.011,.011,.011,.011]
    for it,scale in enumerate(scales):
        x,y,er,nx,ny=residuals()
        w,qual=reliability(x,y,er,binz,n,scale,no)
        if no:
            w*=1-.84*(np.minimum(1.,pts[:,2]/h))**2.8
        entries=np.hstack((split*nx[:,None],split*ny[:,None],split))
        A=coo_matrix((entries.ravel(),(Jrow,Jcol)),(len(q),len(state))).tocsr()
        rise=d1@state[2*n:3*n]
        sw=(36. if no else 5.)*np.clip((rise+.0001)/.0007,0,1)
        monotone=bmat([[gram(d1,sw)]],format='coo')
        Pm=P+coo_matrix((monotone.data,(monotone.row+2*n,monotone.col+2*n)),shape=P.shape).tocsr()
        normal=(A.T@A.multiply(w[:,None])+Pm).tocsc()
        step=spsolve(normal,A.T@(w*er)+rhs-Pm@state,permc_spec='MMD_AT_PLUS_A')
        state+=step*(.84 if it<5 else .94)
        state[2*n:3*n]=np.clip(state[2*n:3*n],.0001,.5)
        if it>=7 and abs(step).max()<.000035: break
    x,y,er,_,_=residuals()
    w,qual=reliability(x,y,er,binz,n,scales[-1],no)
    def accum(a): return np.bincount(binz,a,minlength=n)
    near=abs(er)<(scales[-1]*1.1)
    scatter=np.sqrt(accum(w*er**2)/(qual+1e-6))
    inside=accum((er<-scales[-1]*.85).astype(float))
    outside=accum((er>scales[-1]*.85).astype(float))
    cnt=accum(near.astype(float))
    imbalance=norm(np.column_stack([accum(w*d/(norm(np.c_[x,y])+1e-7)) for d in (x,y)]))/(qual+1e-6)
    taper=ref+B@state[3*n:]
    return np.stack([*state[:3*n].reshape(3,n),taper,ref,qual,scatter,imbalance,
                     np.log1p(cnt),inside/(inside+cnt+1),outside/(outside+cnt+1)],axis=1),state[3*n:]


COLUMNS=('z','B','J','x','y','taper','prior','support','scatter','imbalance','log_shell',
         'inside','outside','log_density','span','close_share','height','log_total')
C={k:i for i,k in enumerate(COLUMNS)}

def extract(xyz,tree):
    # No fitted cross-tree quantities. Height is owned entirely by this cloud.
    rng=np.random.default_rng(sub_seed('geometry/'+tree))
    no=source(tree)=='NO'
    p=xyz[np.argsort(xyz[:,2])]
    h=p[-1,2]
    assert 3<h<120
    grid=np.arange(6,int(np.ceil(h+2))*10+1)/10.
    B=naive(p,grid,np.random.default_rng(sub_seed('baseline/'+tree)))
    seed,tip,canopy=anchor(p,h,rng,no)
    zz,path=coarse(p,h,seed,tip,rng,no)
    z=np.arange(.3,h+.21,.2)
    init=np.column_stack([np.interp(z,zz,v) for v in path.T])
    pts=fit_points(p,z,init,rng,no)
    fit,beta=joint(pts,z,init,h,no)
    xx,yy,rad,taper,ref=fit[:,:5].T
    profile=[]
    for j,t in enumerate(z):
        q=interval(p,t-.10,t+.10)
        r=norm(sample(q[:,:2],1100,rng)-fit[j,:2])
        profile.append([np.log1p(len(q)),np.quantile(r,.8) if len(r) else 0.,
                        np.mean(r<rad[j]+.09) if len(r) else 0.])
    fields=np.c_[fit[:,5:],profile]
    def interp(v): return np.interp(grid,z,v)
    # A soft guard above the measured top tapers small terminal radii to zero.
    d=2*interp(rad)
    d=np.minimum(d,np.maximum(0.,.025*(grid[-1]-grid)))
    d[grid>h]=np.interp(h,grid,d)*np.maximum(0.,(grid[-1]-grid[grid>h])/(grid[-1]-h))
    extras=np.column_stack([interp(v) for v in fields.T])
    a=np.c_[grid,B,d,interp(xx),interp(yy),2*interp(taper),2*interp(ref),extras,
            np.full_like(grid,h),np.full_like(grid,np.log(len(p)))]
    assert a.shape==(len(grid),len(COLUMNS)) and np.isfinite(a).all() and np.min(a[:,1:3])>=0
    diag=dict(seed=seed.tolist(),tip=tip.tolist(),canopy=canopy.tolist(),coefficients=beta.tolist(),
              points=len(p),used=len(pts),max_z=h,min_z=p[0,2],axis_tip_gap=norm(tip-fit[-1,:2]),
              base_to_canopy=norm(fit[5,:2]-canopy),n_dense=len(grid),min_step=np.diff(d).min(),
              max_step=np.diff(d).max(),mean_support=np.mean(fit[:,5]),diameter_13=d[7],
              diameter_rel=np.interp([.2*h,.4*h,.6*h,.8*h,.95*h],grid,d).tolist())
    return a,diag
