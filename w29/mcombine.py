"""W29 stem fusion on one complete height grid. All public inputs are in metres."""

import hashlib
import json
import math

import numpy as np
from scipy.sparse import bmat, coo_matrix, diags, eye
from scipy.sparse.linalg import spsolve

__all__ = ["combine"]

# Frozen five-fit calibration, in excluded-fold order K = 0, 1, 2, 3, 4.
# Retain the original JSON bytes (including the trailing newline) for verification.
_NO5 = (
    b'[{"center":3.2198980721285366,"intercept":-0.9681666137027005,"scale":0.495949950492593,"slope":3.9278517968967153},'
    b'{"center":3.180375283473266,"intercept":-0.6286824493696774,"scale":0.5085160214825973,"slope":3.850168014374957},'
    b'{"center":3.082128386969205,"intercept":-0.38693277039444274,"scale":0.4699985530596731,"slope":3.7582417480851653},'
    b'{"center":3.1167991589184942,"intercept":-0.650566473506419,"scale":0.5045462541894337,"slope":5.101839020105112},'
    b'{"center":3.271939774217882,"intercept":-0.5845960202159038,"scale":0.4113660629893215,"slope":3.161976402906198}]\n'
)


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _models():
    digest = "323c414eb3f5efa85e27601c223ec2c4354236c22fda1497b92f8691ddc58682"
    _require(type(_NO5) is bytes and hashlib.sha256(_NO5).hexdigest() == digest,
             "NO calibration digest mismatch")
    fits = json.loads(_NO5)
    _require(len(fits) == 5, "Expected five NO fits")
    for model in fits:
        _require(set(model) == {"center", "scale", "intercept", "slope"}
                 and all(math.isfinite(v) for v in model.values()) and model["scale"] > 0,
                 "Invalid NO coefficients")
    return fits


def _finite(a, name):
    _require(type(a) is np.ndarray and a.dtype == np.float64 and np.isfinite(a).all(),
             f"{name} must be a finite float64 array")


def _seven(a):
    return np.asarray([float(format(v, ".7f")) for v in a], dtype=float)


def _support(z, H, T):
    levels = np.arange(.4, H, .25)
    _require(T.shape == (len(levels), 9) and np.array_equal(T[:, 0], levels),
             "Expected the complete nine-column v4 track")
    h, q, ok = T[:, [0, 3, 6]].T
    _require(((ok == 0.) | (ok == 1.)).all(), "Invalid cylinder validity flags")
    out = np.zeros(len(z))
    use = z < H
    w = np.exp(-.5 * ((z[use, None] - h[None, :]) / .38) ** 2)
    _require((w.sum(1) > 0).all(), "Track too far from grid")
    w /= w.sum(1, keepdims=True)
    out[use] = (w * (ok * np.clip(q, 0., 1.))).sum(1)
    return np.clip(out, 0., 1.)


def _fixed(z, H, q, D):
    mean = D.mean(1)
    y = mean * 1000.
    step = np.diff(z)
    residual = np.zeros_like(y)
    residual[1:-1] = ((step[:-1] * y[2:] + step[1:] * y[:-2])
                      / (step[:-1] + step[1:]) - y[1:-1])
    residual[:2] = 0.
    residual[1:-1] *= (y[:-2] > 0) & (y[2:] > 0) & (z[2:] < H)
    c3, cv2, _, x2 = D.T * 1000.
    shift = (.5 * (1 - q) * (10. * np.tanh(residual / 10.))
             + np.clip(.5 * q * (cv2 - c3) + .25 * (x2 - c3), -8., 8.))
    return _seven(np.where((z < H) & (mean > 0.), np.maximum(0., mean + shift * .001), mean))


def _fade(z, H, base, s2):
    _finite(s2, "S2")
    _require(s2.shape == z.shape and s2.min() >= 0. and s2.max() < 2.,
             "Expected an aligned S2 vector in metres")
    _require(not np.any((s2[:-1] <= 0.) & (s2[1:] > 0.)) and not np.any(s2[z >= H] > 0.),
             "S2 has a gap or a positive tail")
    use = (s2 > 0.) & (base > 0.) & (z < H)
    weight = .15
    if s2[0] > 0.:
        k = np.flatnonzero(s2 == 0.)[0]
        top = min(H, .5 * (z[k - 1] + z[k]))
        weight = weight * np.clip((top - z) / 7., 0., 1.)
    return _seven(np.where(use, np.maximum(0., base + np.clip(s2 - base, -.03, .03) * weight), base))


def _fit_axis(xyz, H, no):
    # The axis fit and the subsequent cross-section fit use distinct sorting rules.
    rng = np.random.default_rng(12272026)
    points = xyz[np.argsort(xyz[:, 2])]
    start, tip, _ = anchor(points, H, rng, no)
    heights, path = coarse(points, H, start, tip, rng, no)
    z = np.arange(.3, H + .21, .2)
    init = np.column_stack([np.interp(z, heights, v) for v in path.T])
    pts = fit_points(points, z, init, rng, no)
    fit, _ = joint(pts, z, init, H, no)
    _require(np.isfinite(fit).all(), "Non-finite axis fit")
    grid = np.arange(6, int(np.ceil(H + 2)) * 10 + 1) / 10.
    return grid, z, fit


def _angles(xyz, H):
    grid, levels, fit = _fit_axis(xyz, H, False)
    x, y, r = [np.interp(grid, levels, col) for col in fit[:, :3].T]
    d = np.minimum(2 * r, np.maximum(0., .025 * (grid[-1] - grid)))
    d[grid > H] = np.interp(H, grid, d) * np.maximum(0., (grid[-1] - grid[grid > H]) / (grid[-1] - H))
    axis = np.c_[grid, d, x, y][(grid >= 9) & (grid <= H + .2)]
    corrections = {}
    for row in tree(xyz, H, axis):
        diameter = row["oval_diam_mm"]
        w = .25 * row["oval_quality"] * (row["bent_quality"] > 0)
        bent = np.clip(diameter - row["bent_diam_mm"], -15., 15.)
        fixed = np.clip(diameter - row["oval_fixed_mm"], -15., 15.)
        corrections[row["z"]] = round(float(.5 * (bent + fixed) * w), 6)
    return corrections


def _finland(xyz, z, H, base, s2):
    faded = _fade(z, H, base, s2)
    if len(xyz) < 36 or H < 10.5:
        return faded
    corrections = _angles(xyz, H)
    _require(set(corrections) == set(range(10, int(H - .5) + 1))
             and all(math.isfinite(d) and abs(d) <= 3.75 for d in corrections.values()),
             "Invalid angular corrections")
    return _seven([max(0., y + round(float(corrections.get(h, 0.)), 6) * .001) if y > 0 else y
                   for h, y in zip(z, faded)])


def _segments(xyz, H, lower, middle):
    grid, levels, fit = _fit_axis(xyz, H, True)
    original = np.arange(len(grid)) % 2 == 1
    low = (grid >= 1.3) & (grid < .35 * H) & original
    mid = (grid >= .35 * H) & (grid < .6 * H) & original

    def summarize(mask, expected):
        _require(len(expected) > 5 and np.array_equal(grid[mask], expected),
                 "Incomplete NO segment")
        values = np.interp(grid[mask], levels, fit[:, 8])
        counts = np.rint(np.expm1(values))
        _require(np.all((counts >= 0) & (counts <= 600))
                 and np.max(abs(np.expm1(values) - counts)) < 1.e-6,
                 "Invalid NO counts")
        signal = float(values.mean())
        _require(abs(np.log1p(counts).mean() - signal) < 1.e-9, "NO count mean mismatch")
        return signal

    return summarize(low, lower), summarize(mid, middle)


def _norway(xyz, z, H, D):
    models = _models()
    mean = _seven(D.mean(1))
    nodes = np.arange(13, int(np.ceil(10 * H)) + 1, 2) / 10.
    lower = nodes[nodes < .35 * H]
    middle = nodes[(nodes >= .35 * H) & (nodes < .60 * H)]
    if len(xyz) < 36 or min(len(lower), len(middle)) <= 5:
        return mean
    # Validate both windows. Normalize at the lower anchors and use the middle signal.
    low_signal, signal = _segments(xyz, H, lower, middle)
    _require(all(math.isfinite(x) and x >= 0. for x in (low_signal, signal)),
             "Invalid NO measurement")
    anchor = np.median(np.maximum(.03, np.interp(lower, z, mean)))
    u = np.minimum(1., mean / anchor)
    offsets = []
    for model in models:
        v = np.clip((signal - model["center"]) / model["scale"], -3., 3.)
        d = np.clip(model["intercept"] + model["slope"] * v, -12., 12.)
        offsets.append(np.clip(u * d * .001, -.08 * mean, .08 * mean))
    return _seven(mean + np.mean(offsets, axis=0))


def combine(s, xyz, z, H, T, D, s2):
    """Fuse C3, Cv2, S3 and X2 in that order. Only FI takes an unrounded S2 vector."""
    _require(type(s) is str and s in ("FI", "NO", "SE"), "Unknown acquisition source")
    for a, name in ((xyz, "XYZ"), (z, "z"), (T, "T"), (D, "D")):
        _finite(a, name)
    _require(xyz.ndim == 2 and xyz.shape[1] == 3 and len(xyz) > 0, "Expected one XYZ cloud")
    _require(type(H) in (float, np.float64, int) and 3 < H < 120 and H == xyz[:, 2].max(),
             "Height must be the raw cloud maximum")
    H = float(H)
    _require(np.array_equal(z, np.r_[.6, 1.3, np.arange(2, math.ceil(H) + 3)]),
             "Expected the full untrimmed height grid")
    _require(D.shape == (len(z), 4) and D.min() >= 0. and D.max() < 2.,
             "Expected four parent diameters in metres")
    D = np.ascontiguousarray(D)
    _require(np.array_equal(D.ravel(), _seven(D.ravel())), "Parent precision mismatch")
    if s != "FI":
        _require(s2 is None and np.array_equal(D[:, 0], D[:, 3]), "Unexpected S2 or X2")
    q = _support(z, H, T)
    if s == "NO":
        y = _norway(xyz, z, H, D)
    else:
        y = _fixed(z, H, q, D)
        if s == "FI":
            y = _finland(xyz, z, H, y, s2)
    _require(y.shape == z.shape and np.isfinite(y).all() and y.min() >= 0.
             and np.array_equal(y, _seven(y)), "Invalid final diameter vector")
    return y


# Joint axis fit for both acquisition geometries.


def norm(x):
    return np.sqrt((x*x).sum(axis=-1))


def sample(a,n,rng):
    return a if len(a)<=n else a[rng.choice(len(a),n,replace=False)]


def interval(p,l,h):
    i,j=np.searchsorted(p[:,2],(l,h))
    return p[i:j]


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


# Finnish cross-section fit. Coefficients are in millimetres.

WINDOW=.50
SECTORS=32
MODELS={'straight':(0,1,2,3,4,5),'bent':tuple(range(8)),'oval':tuple(range(10))}
# Local axial coordinates of -1 and +1 correspond to -50 and +50 cm.
# The prior covers radius, taper, center, tilt, bend and second harmonics.
PRIOR=np.array([14.,5.,18.,18.,12.,12.,5.,5.,4.,4.])
FIELDS='diam_mm quality mass occupied arc_deg center_shift projection oval_amp fixed_mm rms info_center info_shape ridge_center ridge_shape bend_mm'.split()


def local_points(p,z,seed):
    """Use sorted points and rotate into the plane normal to the local axis."""
    lo,hi=np.searchsorted(p[:,2],[z-.63,z+.63])
    a=p[lo:hi]
    ends=[z-.5,z,z+.5]
    v=np.stack([np.interp(ends,seed[:,0],x) for x in seed[:,1:].T],axis=1)
    R=v[1,0]*500.
    slope=(v[2,0]-v[0,0])*250.
    tilt=v[2,1:]-v[0,1:]
    f=np.sqrt(1+tilt@tilt)
    xy=a[:,:2]-v[1,1:]
    dz=a[:,2]-z
    dot=xy@tilt
    h=(dz+dot)/(f*WINDOW)
    uv=(xy-np.outer((dot/(1+f)+dz)/f,tilt))*1000.
    radius=np.hypot(uv[:,0],uv[:,1])
    ok=(abs(h)<=1)&(abs(radius-R-slope*h)<=37.)
    inds=np.flatnonzero(ok)
    if len(inds)>4800:
        inds=inds[np.linspace(0,len(inds)-1,4800,dtype=int)]
    return uv[inds],h[inds],float(R),float(slope),float(np.linalg.norm(tilt))


def design(uv,h,R,slope,b):
    center=b[2:4]+h[:,None]*b[4:6]+(h*h)[:,None]*b[6:8]
    offset=uv-center
    rho=np.maximum(np.hypot(offset[:,0],offset[:,1]),1.e-7)
    x,y=(offset/rho[:,None]).T
    c=x*x-y*y
    s=2*x*y
    profile=R+b[0]+(slope+b[1])*h+b[8]*c+b[9]*s
    e=rho-profile
    # Negative center derivative of the radius error with second-order harmonics.
    a=2*(-b[8]*s+b[9]*c)/rho
    u,v=x+a*y,y-a*x
    X=np.column_stack([np.ones(len(h)),h,u,v,h*u,h*v,h*h*u,h*h*v,c,s])
    return e,X,x,y,center


def projected(X,w,terms):
    """Report unpenalized and penalized information ratios after removing nuisance terms."""
    N=X[:,terms]
    total=w.sum()
    W=N*np.sqrt(w)[:,None]
    h=np.sqrt(w)
    # Direct least squares avoids squaring the condition number.
    residual=h-W@np.linalg.lstsq(W,h,rcond=1.e-10)[0]
    plain=(residual@residual)/total
    rhs=N.T@w
    penalized=1.-rhs@np.linalg.solve(W.T@W+np.diag((6./PRIOR[list(terms)])**2),rhs)/total
    return float(np.clip(plain,0,1)),float(np.clip(penalized,0,1))


def estimate(uv,h,R,slope,kind,weights):
    cols=list(MODELS[kind])
    b=np.zeros(10)
    reg=(6./PRIOR[cols])**2
    empty={name:0. for name in FIELDS}
    empty['diam_mm']=2*R
    for scale in (20.,14.,10.,7.,6.,6.,6.):
        e,X,x,y,center=design(uv,h,R,slope,b)
        w=weights/(1+(e/scale)**2)**2
        if w.sum()<2.0:
            return empty
        A=X[:,cols]
        step=np.linalg.solve((A.T*w)@A+np.diag(reg),A.T@(w*e)-reg*b[cols])
        b[cols]+=step
        if (R+b[0]<6 or abs(b[0])>24 or np.linalg.norm(b[2:4])>38 or
            np.linalg.norm(b[6:8])>18 or np.linalg.norm(b[8:10])>min(12.,.25*R)):
            return empty
    e,X,x,y,center=design(uv,h,R,slope,b)
    w=weights/(1+(e/6.)**2)**2
    mass=w.sum()
    if mass<2.0:
        return empty
    use=np.flatnonzero((abs(e)<9)&(w>1.e-7))
    if len(use)<20:
        return empty
    # The largest empty sector defines the covered arc. Occupancy distinguishes separated arcs.
    az=np.arctan2(y,x)
    ordered=np.sort(az[use])
    arc=np.degrees(2*np.pi-np.diff(np.r_[ordered,ordered[0]+2*np.pi]).max())
    bins=np.floor((az+np.pi)*SECTORS/(2*np.pi)).astype(int)%SECTORS
    occupied=np.count_nonzero(np.bincount(bins,w,minlength=SECTORS)>.18)
    ctr_terms=tuple(i for i in cols if 0<i<8)
    c,cp=projected(X,w,ctr_terms)
    a,ap=projected(X,w,ctr_terms+(8,9))
    _require(a<=c+1.e-7 and ap<=cp+1.e-7 and a<=ap+1.e-7 and c<=cp+1.e-7,
             "Inconsistent angular information ratios")
    shift=(x*center[:,0]+y*center[:,1])@w/mass
    fixed=2*((np.hypot(uv[:,0],uv[:,1])-h*slope)@w/mass)
    rms=np.sqrt((e*e)@w/mass)
    quality=(mass/(mass+20.))*min(1.,occupied/10.)/(1+(rms/8.)**2)
    return dict(zip(FIELDS,map(float,[2*(R+b[0]),quality,mass,occupied,arc,np.linalg.norm(b[2:4]),
                         2*shift,np.linalg.norm(b[8:10]),fixed,rms,c,a,cp,ap,np.linalg.norm(b[6:8])])))


def measure(uv,h,R,slope):
    if len(h)<36 or R<8:
        return {k:{name:(2*R if name=='diam_mm' else 0.) for name in FIELDS} for k in MODELS}
    # Share a 32 by 6 cell grid across fits and bound the influence of dense views.
    bins=((np.arctan2(uv[:,1],uv[:,0])+np.pi)*SECTORS/(2*np.pi)).astype(int)%SECTORS
    cell=bins+SECTORS*np.minimum(5,((h+1)*3).astype(int))
    weights=1./(np.bincount(cell)[cell]+2.)
    return {k:estimate(uv,h,R,slope,k,weights) for k in MODELS}


def tree(xyz,H,seed):
    p=xyz[np.argsort(xyz[:,2],kind='stable')]
    rows=[]
    for z in range(10,int(np.floor(H-.5))+1):
        uv,h,R,slope,tilt=local_points(p,z,seed)
        out=measure(uv,h,R,slope)
        rows.append(dict(z=z,seed_mm=R*2,n=len(h),tilt=tilt,
                         **{k+'_'+f:value for k,r in out.items() for f,value in r.items()}))
    return rows
