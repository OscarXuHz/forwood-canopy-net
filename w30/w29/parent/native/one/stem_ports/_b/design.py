"""Stage 2. Feature maps of the frozen geometry only, one tree at a time."""
import numpy as np
from .geometry import norm
from .._metrics import source

def nearby(a,scale):
    # Shape-preserving edge convention at the bottom and top.
    g=np.arange(-int(np.ceil(3*scale)),int(np.ceil(3*scale))+1)
    k=np.exp(-.5*(g/scale)**2)
    return np.convolve(np.pad(a,len(g)//2,mode='edge'),k/k.sum(),mode='valid')

def unit(z,H):
    u=np.minimum(1,z/H)
    a=(1-u)*(1+.76*u+.52*u*u)
    a*=1+.25*np.exp(-z/1.38)
    return a/np.interp(1.3,z,a)

def signals(d):
    z=d['z']; H=float(d['H']); g=d['geo']; a=d['s']; b=d['broad']
    def obs(m):
        # data quality includes inner void, proportion outside bark, directional coverage
        q=m[:,1]*np.exp(-2.2*m[:,12]-.8*m[:,13])
        v=2*(.36*m[:,0]+.48*m[:,9]+.16*m[:,7])
        return q,v
    qa,da=obs(a); qb,db=obs(b)
    weight=.57*qa+.43*qb
    val=(.57*qa*da+.43*qb*db+.004*g)/(weight+.004)
    soft=weight/(weight+.18)
    return val,weight,soft

def state(d,obs,q,variant):
    """Latent taper as robust, shape-regularized regression, conditional on section reliability."""
    z=d['z']; H=float(d['H']); g=d['geo']; u=np.minimum(1,z/H)
    shape=unit(z,H)
    at=np.interp(1.3,z,g)
    mask=(z>=.65)&(z<min(5.,H*.48))
    scale=np.median((g/(shape+.0001))[mask]) if mask.any() else at
    dbh=.5*scale+.5*at
    mu=shape*dbh
    n=len(z)
    D=np.diff(np.eye(n),axis=0)
    K=np.diff(D,axis=0)
    # Integrated deviations from expected slope, with tighter regularization in the crown.
    C=(1.0 if variant else .32)*(.7+u[1:]**2)
    M=(D.T*C)@D+(K.T*((36. if variant else 8.)*(1-.91*np.exp(-z[1:-1]/.96))))@K
    soft=(.006 if variant else .0015)+(.075 if variant else .018)*u**5
    soft[-1]+=1.5
    prior=M@mu+soft*mu
    ref=mu.copy()
    for it in range(6):
        r=obs-ref
        base=q**1.18
        tol=(.056 if it==0 else (.025 if it==1 else .012))+(.018-.012*q)*(1-u*.35)
        asymmetric=1+u*np.maximum(np.sign(r),0)*.55
        w=base/(1+(r*asymmetric/tol)**2)**(1.2 if it>1 else .65)
        # quadratic penalty against implausible increases and abrupt losses
        slope=D@ref
        hi=.00035 if variant else .001
        lo=-.007-.019*np.exp(-z[1:]/1.05)
        f=18.*(slope>hi)+8.*(slope<lo)
        if it<1:f*=0
        rhs=prior+w*obs+D.T@(f*np.clip(slope,lo,hi))
        ref=np.linalg.solve(M+np.diag(w+soft)+(D.T*f)@D,rhs)
    return np.maximum(ref,0),mu

def maps(d,t):
    z=d['z']; H=float(d['H']); g=d['geo']; u=np.clip(z/H,0,1)
    val,q,soft=signals(d)
    loose,mu=state(d,val,q,0)
    tight,_=state(d,val,q,1)
    root=.58*tight+.42*loose
    dbh=np.interp(1.3,z,root)
    at=lambda f:np.interp(f*H,z,root)
    one=np.ones_like(z)
    src=source(t)
    meta=[one*(src==s) for s in ('FI','NO','SE')]
    # A population taper model, its tree-specific version, and a shape correction model.
    base=np.column_stack([one,u,u*u,np.sqrt(1-u),np.exp(-z/.9),np.exp(-z/3),
                          np.exp(-((z-1.3)/.34)**2),*[np.exp(-.5*((u-h)/.145)**2) for h in (.12,.32,.53,.71,.89)]])
    H0=(H-25)/7; D0=(dbh-.28)/.09; slender=(dbh/H-.011)/.0036
    trees=[1,H0,D0,slender,D0*D0*.2,*[.83*float(src==s) for s in ('NO','SE')],
           .55*H0*(src=='NO'),.55*D0*(src=='NO'),.4*D0*(src=='SE')]
    anchors=[np.clip((at(h)-np.interp(h,u,mu))/.036,-2.8,2.8) for h in (.14,.25,.4,.55,.69,.8)]
    anchors+=[np.clip((np.interp(.6,z,g)-dbh)/.025,0.,2.3)]
    A=np.column_stack([base*x for x in trees])
    B=np.column_stack([A]+[base*x for x in anchors])
    arrays=[u,u*u,np.exp(-z/1.6),np.exp(-z/.46),np.exp(-((z-1.3)/.4)**2),
            one*H0,one*D0,one*slender,*meta,root,mu,g-root,tight-loose,root-mu,
            q,soft,(val-root)*soft,nearby(q,5),nearby(q,14),
            np.gradient(root,.2),np.gradient(g,.2),np.gradient(mu,.2),
            np.gradient(nearby(root-mu,5),.2),np.gradient(np.gradient(root,.2),.2),
            norm(np.gradient(d['axis'],.2,axis=0)),d['w'],d['raw']*2-root]
    for m in [d['s'],d['broad']]:
        wt=m[:,1]/(.1+m[:,1])
        arrays += [wt*(2*m[:,0]-root),wt*(2*m[:,9]-root),wt*(m[:,7]-m[:,0]),wt*(m[:,6]-m[:,0]),
                   wt*(m[:,7]-m[:,5]),wt*(m[:,8]-m[:,7]),m[:,1],np.log1p(m[:,3]),m[:,4],
                   m[:,10],m[:,11],m[:,12],m[:,13],m[:,14]]
    arrays += [np.full_like(z,x) for x in anchors]
    arrays += [one*np.mean(q),one*np.mean(q[(u<.5)]),one*np.mean(q[(u>.5)]),one*np.log(1+float(d['npts'])/H)]
    local=[q,soft*(val-root),loose-tight,mu-root,g-root,np.gradient(root,.2),np.gradient(g,.2),
           np.log1p(d['broad'][:,3]),d['broad'][:,12],d['broad'][:,13],d['broad'][:,14],d['s'][:,7]-d['s'][:,5]]
    context=[nearby(a,l) for a in local for l in (2.,7.)]
    offsets=[np.interp(z+off,z,a) for a in local[:6] for off in (-2.,-.6,.6,2.)]
    X=np.column_stack(arrays+context+offsets)
    # Ridge maps use explicit source interactions and smooth basis functions.
    slim=np.column_stack([q,soft,nearby(q,5),u,root,root-mu,loose-tight,g-root,
                          np.gradient(root,.2),np.gradient(g,.2),soft*(val-root),nearby(soft*(val-root),3),
                          d['s'][:,7]-d['s'][:,5],d['s'][:,8]-d['s'][:,7],d['broad'][:,14],
                          d['broad'][:,12],d['broad'][:,13],np.log1p(d['broad'][:,3])])
    out=dict(X=X,A=A,B=B,slim=slim,z=z,H=H,grid=d['grid'],geo=d['base'],root=root,mu=mu,loose=loose,tight=tight,
             src=np.asarray([float(src==s) for s in ('FI','NO','SE')]))
    assert all(np.isfinite(a).all() for a in out.values())
    return out
