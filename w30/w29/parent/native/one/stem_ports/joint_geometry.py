import numpy as np
from scipy.ndimage import gaussian_filter1d,median_filter
from ._metrics import source,grid,interpolate
def circle(xy, rng, prior=None):
    # 三点定圆，按贴近圆周的点数和方位覆盖加权
    if len(xy)<10:
        return None
    p = xy[rng.choice(len(xy), min(len(xy),400),replace=False)]
    a,b,c = p[rng.integers(len(p),size=(3,220 if prior is None else 60))]
    u,v = b-a,c-a
    det = 2*(u[:,0]*v[:,1]-u[:,1]*v[:,0])
    ok = abs(det)>1e-5
    u,v,a,det = u[ok],v[ok],a[ok],det[ok]
    delta = ((u*u).sum(1)[:,None]*v-(v*v).sum(1)[:,None]*u)[:,::-1]*[1,-1]/det[:,None]
    centers = a+delta
    radii = np.linalg.norm(delta,axis=1)
    valid = (radii>.023)&(radii<.38)
    if prior is not None:
        center,r = prior
        valid &= (np.linalg.norm(centers-center,axis=1)<.09)&(abs(radii-r)<.042)
        centers = np.vstack((centers[valid],center))
        radii = np.r_[radii[valid],r]
    else:
        centers,radii = centers[valid],radii[valid]
    if not len(radii):
        return None
    x,y = p[:,0]-centers[:,0,None],p[:,1]-centers[:,1,None]
    err = np.abs(np.sqrt(x*x+y*y)-radii[:,None])
    weight = 1/(1+(err/.012)**2)
    scores = weight.sum(1)
    if prior is not None:
        scores *= np.exp(-.5*((radii-r)/.026)**2)
    j = scores.argmax()
    center,r = centers[j], radii[j]
    if scores[j]<7:
        return None
    for width in [.025,.015,.010]:
        offset = p-center
        d = np.maximum(np.linalg.norm(offset,axis=1),1e-6)
        w = 1/(1+((d-r)/width)**2)
        A = np.column_stack((offset/d[:,None],np.ones(len(p))))*w[:,None]
        step = np.linalg.solve(A.T@A+np.eye(3)*.4,A.T@((d-r)*w))
        center,r = center+step[:2], r+step[2]
    near = p[abs(np.linalg.norm(p-center,axis=1)-r)<.018]-center
    sectors = len(np.unique(np.floor(np.arctan2(near[:,1],near[:,0])*6/np.pi)))
    if sectors<4 or not .008<r<.38:
        return None
    return center,r,sectors*len(near)/len(p)
def profile(points):
    rng = np.random.default_rng(2026)
    a = points[np.argsort(points[:,2])]
    z = a[:,2]
    H = max(float(z[-1]),2.)
    h = np.arange(.3,H,.25)
    def slice_at(t, half):
        lo,hi = np.searchsorted(z,[t-half,t+half])
        return a[lo:hi,:2]
    choices = []
    for t in np.arange(.8,min(5,H),.5):
        xy = slice_at(t,.23)
        if len(xy)<10:
            continue
        if len(xy)>6000:
            xy = xy[rng.choice(len(xy),6000,replace=False)]
        cells,n = np.unique(np.floor(xy/.35).astype(int),axis=0,return_counts=True)
        seed = (cells[n.argmax()]+.5)*.35
        for region in [xy,xy[np.linalg.norm(xy-seed,axis=1)<.55]]:
            fit = circle(region,rng)
            if fit is not None:
                choices.append((t,*fit))
    if choices:
        def support(candidate):
            t,c,r,q = candidate
            return sum(min(w,5) for u,b,s,w in choices if np.linalg.norm(b-c)<.12+.04*abs(t-u) and abs(r-s)<.04)+q*.2
        start,center,r0,_ = max(choices,key=support)
    else:
        start,center,r0 = 1.3,np.median(a[:,:2],axis=0),.005*H
    anchor = np.argmin(abs(h-start))
    track = np.zeros((len(h),4))
    for direction in [1,-1]:
        c,r = center,r0
        slope = np.zeros(2)
        for i in range(anchor,len(h) if direction==1 else -1,direction):
            t = h[i]
            xy = slice_at(t,.155)
            c0 = c+slope
            expected = r*max(.65,(H-t)/max(.25,H-t+.25*direction))**.68 if t>2 and direction>0 else r
            xy = xy[np.sum((xy-c0)**2,axis=1)<(r+.12)**2]
            fit = circle(xy,rng,(c0,expected))
            quality = 0
            if fit is not None:
                b,s,q = fit
                if q>.6 and abs(s-expected)<.025 and np.linalg.norm(b-c0)<.055:
                    slope = np.clip(.65*slope+.35*(b-c),-.025,.025)
                    c0,expected,quality = b,s,q
            if not quality:
                slope *= .83
            c,r = c0,max(.003,expected)
            track[i] = *c,r,quality
    # 冠层缺测时逐渐回归由下段估计的锥度
    radius = median_filter(track[:,2],5,mode='nearest')
    dbh = np.interp(1.3,h,radius)
    taper = dbh*np.clip((H-h)/(H-1.3),0,1)**.72
    confidence = gaussian_filter1d(np.clip(track[:,3]/2,0,1),3)
    alpha = np.clip(confidence*2,0,1)
    radius = np.clip(alpha*radius+(1-alpha)*taper,.53*taper,1.45*taper+.01)
    radius = gaussian_filter1d(radius,1)
    levels = grid(np.ceil(H)+2)
    stem = [(float(t),float(2*np.interp(t,h,radius,right=0))) for t in levels]
    x,y = [np.interp(z,h,gaussian_filter1d(track[:,j],.65)) for j in [0,1]]
    dist = np.hypot(a[:,0]-x,a[:,1]-y)-np.interp(z,h,radius)
    bins = np.arange(0,H+.02,.01)
    counts = []
    for lo,hi in [(-.02,.02),(.02,.07),(.07,.16),(.16,.35),(.35,.7)]:
        counts.append(np.histogram(z[(dist>=lo)&(dist<hi)],bins)[0])
    return stem,np.asarray(counts),H,float(np.mean(track[:,3]>0))
def refine(P,C,S,r,sparse):
    # 残差到圆周的距离，联合更新圆心、中心线倾斜和半径。
    if len(P)<9:return C,S,r,0.,0.,0.
    z=P[:,2]
    x0=np.r_[C,S,r]
    x=x0.copy()
    for scale in ([.04,.029,.022,.017,.014,.012] if sparse else [.026,.018,.012,.009,.007,.005]):
        xy=P[:,:2]-x[:2]-z[:,None]*x[2:4]
        rad=np.linalg.norm(xy,axis=1).clip(1e-7)
        e=rad-x[4]+.004*z
        w=1/(1+(e/scale)**2)
        unit=xy/rad[:,None]
        A=np.column_stack([unit,unit*z[:,None],np.ones(len(z))])*w[:,None]
        reg=np.diag([.7,.7,1.,1.,1.3])*(1 if sparse else 2.)
        x+=np.linalg.solve(A.T@A+reg,A.T@(e*w)+reg@(x0-x))
    inlier=abs(e)<(.025 if sparse else .012)
    angles=np.floor(np.arctan2(xy[inlier,1],xy[inlier,0])*8/np.pi)
    sectors=len(np.unique(angles))
    n=inlier.sum()
    inside=np.sum(e<(-.035 if sparse else -.02))
    q=(sectors/16)*min(1,n/(36 if sparse else 130))*n/max(1,n+3*inside)
    return x[:2],x[2:4],x[4],q,n,inside
def trace(a,H,sparse):
    a=a[np.argsort(a[:,2])]
    z=a[:,2]
    rng=np.random.default_rng(2026)
    def slice_at(t,half,c=None,cut=None,limit=2000):
        lo,hi=np.searchsorted(z,[t-half,t+half])
        p=a[lo:hi]
        if c is not None:p=p[np.sum((p[:,:2]-c)**2,axis=1)<cut**2]
        if len(p)>limit:p=p[rng.choice(len(p),limit,replace=False)]
        return p-[0,0,t]
    options=[]
    for t in np.arange(.9,min(6,H*.4),.48):
        p=slice_at(t,.46 if sparse else .18,limit=3000)[:,:2]
        if len(p)<10:continue
        cells,n=np.unique(np.floor(p/.32).astype(int),axis=0,return_counts=True)
        seed=(cells[n.argmax()]+.5)*.32
        fit=circle(p[np.linalg.norm(p-seed,axis=1)<.52],rng)
        if fit:
            c,r,q=fit
            options.append((t,c,r,q))
    if not options:
        options=[(1.3,np.median(a[:,:2],axis=0),.005*H,0)]
    t0,C,r,_=max(options,key=lambda o:sum(min(5,q) for t,c,v,q in options if abs(v-o[2])<.035 and np.linalg.norm(c-o[1])<.1+.045*abs(t-o[0])))
    h=np.arange(.4,H,.25)
    tracks=np.zeros((len(h),9))
    anchor=np.argmin(abs(h-t0))
    for step in (-1,1):
        c,s,v=C,np.zeros(2),r
        bad=0
        for i in range(anchor,len(h) if step>0 else -1,step):
            t=h[i]
            c0=c+s*.25*step
            taper=r*max(.01,(H-t)/(H-t0))**.67
            expected=np.clip(v-.25*step*(.004 if t>1.6 else .011),.58*taper,1.28*taper+.009)
            p=slice_at(t,.53 if sparse else .24,c0,expected+.135)
            b,u,w,q,n,inside=refine(p,c0,s,expected,sparse)
            good=(q>(.15 if sparse else .18) and abs(w-expected)<(.025 if sparse else .013) and np.linalg.norm(b-c0)<.05 and w>.005)
            if good:
                c=b
                s=np.clip(.45*s+.55*u,-.12,.12)
                v=.55*w+.45*expected if sparse else .8*w+.2*expected
                bad=0
            else:
                bad+=1
                c=c0
                s*=.88
                v=expected*.91+.09*taper
            tracks[i]=[t,v,w,q,n,inside,float(good),len(p),np.linalg.norm(s)]
    return tracks
def features(result):
    profile,counts,H,q = result
    z,d = np.array(profile).T
    dbh = d[1]
    rel = np.minimum(1,z/H)
    taper = np.maximum(0,1-rel)**.72
    volume = np.log1p(counts.sum()/H)
    one = np.ones_like(z)
    X = np.column_stack([one,d,dbh*one,H*one,rel,taper,dbh*taper,H*taper,q*one,
                         volume*one,d*q,d*volume,rel**2,one/(z+.5),dbh/(z+.5),
                         taper*volume,taper*q,dbh*H*taper,dbh**2*taper])
    t = np.arange(.605,H,.02)
    j = np.rint((t-.005)*100).astype(int)
    channels = [t,t/H,(t/H)**2,np.exp(-t/2),np.exp(-t/6),np.interp(t,z,d),
                np.full_like(t,H),np.full_like(t,q),np.full_like(t,volume)]
    for c in counts:
        a,b,e,g = [gaussian_filter1d(c.astype(float),sigma)[j] for sigma in [1.8,5,18,60]]
        channels.extend([np.log1p(b),np.log1p(g),np.log((a+.05)/(e+.05)),
                         np.log((b+.05)/(e+.05)), (a-b)/(e+.1),
                         (b-e)/(e+.1), (e-g)/(g+.1), np.sqrt((b+.01)/(g+.01))])
    Y = np.column_stack(channels)
    return z,d,X,t,Y
def make(R,track):
    stem,counts,H,q=R
    z,d=np.asarray(stem).T
    h,v,w,conf,n,inside,good,points,slope=track.T
    sparse=counts.sum()/H<3000
    # 用下段实测半径换算胸径，构造归一化树形。
    ratio=np.maximum(.01,(H-h)/(H-1.3))**.68
    lower=(h>=1.1)&(h<=min(.32*H,6))&(good>0)
    dbh=2*np.median(v[lower]/ratio[lower]) if lower.sum()>=3 else d[1]
    a=np.clip(z/H,0,1)
    b=np.maximum(0,(H-z)/(H-1.3))**.68
    prior=dbh*b
    near=lambda x:np.interp(z,h,x)
    center=near(2*v)
    reliability=near(gaussian_filter1d(conf*good,3))
    obs=2*median_filter(np.where(good,w,v),size=3)
    taper=dbh*ratio
    noise=abs(obs-taper)
    weights=good*conf**2*np.exp(-.5*(noise/.054)**2)
    smoothed=[]
    for length in [1,3,8]:
        s=gaussian_filter1d(weights,length)
        numer=gaussian_filter1d(weights*(obs-taper),length)
        smoothed.append(near(numer/(s+.012)))
    r1,r3,r8=smoothed
    local=prior+r3
    base=np.where(a<.94,local,prior)
    lowerd=np.median(d[(z>1)&(z<min(H*.35,6))]/b[(z>1)&(z<min(H*.35,6))])
    vol=np.log1p(counts.sum()/H)
    # 位置、树形、周向覆盖、相邻截面支持度、主轴斜率与噪声。
    one=np.ones_like(z)
    x=[one,prior,dbh*one,H*one,H*b,dbh*a,b,a,a**2,a**3,1/(z+.5),dbh/(z+.5),np.exp(-z),
       d,d-prior,d[1]*b,lowerd*b,center,center-prior,r1,r3,r8,local,vol*one,vol*prior,q*one,
       reliability,reliability*r3,reliability*(center-prior),reliability*(d-prior),reliability*prior,
       near(gaussian_filter1d(good,4)),near(gaussian_filter1d(slope,3)),near(gaussian_filter1d(np.log1p(n),3)),
       near(gaussian_filter1d(np.log1p(points),3)),near(gaussian_filter1d(inside/(n+3),3)),
       r3*a,r3*(1-reliability),prior*a,prior*a*a,prior*dbh,H*dbh*b]
    cnt=np.vstack([np.sum(counts[:,max(0,int(t*100)-50):int(t*100)+50],axis=1) for t in z])
    x.extend(np.log1p(cnt).T)
    x.extend((cnt/(cnt.sum(1,keepdims=True)+1)).T)
    return z,base,np.column_stack(x),H
def profile2(R,tr):
    z,base,X,H=make(R,tr)
    h,v,w,c,n,inside,good,pts,tilt=tr.T
    b=np.clip((H-z)/(H-1.3),0,1.1)**.68
    t=z/H
    # 用两个独立跟踪器和树高限制下段异常圆。
    f=features(R)
    d=f[1]
    prior=X[:,1]
    low=(z>=1.2)&(z<min(7,H*.34))
    scale=H*.011
    root=np.median([d[1],np.median(d[low]/b[low]),X[0,2],scale])
    root=np.clip(root,H*.005,H*.018)
    a=np.clip(base,root*b-.07,root*b+.07)
    r=np.clip(d,root*b-.09,root*b+.09)
    # 联合两种观测和树形先验。
    ref=.35*a+.40*r+.25*root*b
    cols=[ref,root*b,a,r,X[:,26],X[:,26]*(a-r),a-r,root*t,root*b*t,root*b*t*t,
          d[1]*b,np.full_like(z,root),np.full_like(z,H),b,t,t*t,t**3,
          H*b,1/(z+.5),root/(z+.5),np.exp(-z),X[:,25],X[:,25]*b,
          X[:,23],X[:,23]*b,X[:,33],X[:,35],X[:,34],X[:,32]]
    return z,ref,np.column_stack(cols),H
def design(R,T,s,mode):
    z,base,x,H=(profile2 if s=='NO' else make)(R,T)
    a=z/H
    b=(1-a).clip(0)**.7
    h,v,w,conf,n,inside,good,pts,slope=T.T
    def smooth(y):return np.interp(z,h,gaussian_filter1d(y,5))
    if mode in ['extended','weighted']:
        lower=(h>1)&(h<H*.30)
        d=2*v/(1-h/H).clip(.01)**.7
        lo=np.median(d[lower])
        prior=lo*b
        signed=base-prior
        alpha=smooth(conf*good)
        q0=smooth(np.log1p(n))
        q1=smooth(np.log1p(inside))
        hist=R[1]
        crown=np.log1p(hist[2:].sum(axis=0))
        cover=np.interp(z,np.arange(len(crown))*.01,gaussian_filter1d(crown,60))
        raw=np.array(R[0])[:,1]
        gap=raw-base
        local=base-gaussian_filter1d(base,1.2)
        features=[prior,prior*a,prior*a*a,signed,abs(signed),signed*alpha,gap*alpha,abs(gap),
            gap*b,alpha,q0,q1,cover,cover*gap,cover*signed,local,local*alpha,local*cover,
            signed*b,base*a,base*a*a,base*base,base*H,b/(z+.3),np.exp(-z)*base,
            np.maximum(0,a-.4)**2,np.maximum(0,a-.65)**2]
        if s=='NO':
            base=.65*base+.35*raw
        x=np.column_stack([x,*features])
    return z,base,x,H
_U=np.unique(np.round(np.r_[np.arange(-.15,0.,.01), np.linspace(0.,1.,101)],5))
def _quality(r,t):
    z,v,_,q,_,_,ok,_,_ = np.asarray(t).T
    lo = (z>.7)&(z<min(6.,.4*r[2]))
    if not lo.any():
        return 0., 1.
    diff = abs(2*v[lo]-np.interp(z[lo],*np.asarray(r[0]).T))
    return float(np.mean((q[lo]>.3)&(ok[lo]>0))), float(np.median(diff))
def _relocate(points,H,dbh,shape,spread):
    """Independent cross sections and a continuous path, including above a gap."""
    if points is None or len(points)<24:
        return []
    rng = np.random.default_rng(20261226)
    a = np.asarray(points)
    lim = min(.78*H,18.)
    a = a[(a[:,2]>.36)&(a[:,2]<lim+.24)]
    a = a[np.argsort(a[:,2])]
    nodes,score,parent = [],[],[]
    for z in np.arange(.65,lim,.55):
        i,j = np.searchsorted(a[:,2],[z-.22,z+.22])
        p = a[i:j,:3]
        if len(p)<24:
            continue
        if len(p)>6000:
            p = p[rng.choice(len(p),6000,replace=False)]
        p = p-[0.,0.,z]
        xy = p[:,:2]
        # Overlapping neighbourhoods around several dense cells, plus whole slice.
        cells,num = np.unique(np.floor(xy/.32).astype(int),axis=0,return_counts=True)
        seeds = []
        for ix in np.argsort(-num,kind='stable')[:18]:
            c = (cells[ix]+.5)*.32
            if all(np.linalg.norm(c-b)>.48 for b in seeds):
                seeds.append(c)
            if len(seeds)==3:
                break
        expected = dbh*shape(z)
        for seed in [None]+seeds:
            region = xy if seed is None else xy[np.sum((xy-seed)**2,axis=1)<.55**2]
            fit0 = circle(region,rng)
            if fit0 is None:
                continue
            c,r,_ = fit0
            local = p[np.sum((xy-c)**2,axis=1)<(r+.08)**2]
            c,s,r,q,n,inside = refine(local,c,np.zeros(2),r,False)
            if not (.014<r<.38 and q>=.29 and np.linalg.norm(s)<.38):
                continue
            ratio = np.log(2*r/expected)
            if abs(ratio)>max(.66,3.6*spread):
                continue
            reward = q-.12*(ratio/max(.3,2*spread))**2
            best,prev = 0.,-1
            for ix,(h,b,v,u,w) in enumerate(nodes):
                dz = z-h
                if dz<.45 or dz>2.8:
                    continue
                step = np.linalg.norm(c-b)
                err = np.linalg.norm(c-b-.5*dz*(s+u))
                dr = abs(2*r-2*v*shape(z)/shape(h))
                if step>.055+.30*dz or err>.07+.11*dz or dr>.032+.012*dz:
                    continue
                gain = score[ix]-.1*max(0.,dz/.55-1)-.10*(err/(.04+.06*dz))**2-.09*(dr/.023)**2
                if gain>best:
                    best,prev = gain,ix
            nodes.append((z,c,r,s,q))
            score.append(best+reward)
            parent.append(prev)
    path = []
    ix = int(np.argmax(score)) if nodes else -1
    while ix>=0:
        z,_,r,_,q = nodes[ix]
        path.append((z,2*r,q))
        ix = parent[ix]
    return path[::-1]
def apply(points,r,t,curve,prior,src):
    info = dict(flag=False,reason='unchanged',changed=False)
    if src not in ('FI','SE') or src not in prior or not len(curve):
        return curve,info
    model = prior[src]
    good,gap = _quality(r,t)
    if good>=model['min_good'] and gap<=model['gap']:
        return curve,info
    H = float(r[2])
    dbh = float(np.clip(np.exp(model['intercept']+model['slope']*np.log(H)),model['lo'],model['hi']))
    def shape(z):
        return np.interp((np.asarray(z)-1.3)/(H-1.3),_U,model['taper'])
    heights = np.asarray([h for h,d in curve],float)
    diam = shape(heights)*dbh
    path = _relocate(points,H,dbh,shape,model['spread'])
    route = 'prior'
    if len(path)>=4 and path[-1][0]-path[0][0]>=1.5:
        z,d,q = np.asarray(path).T
        logratio = np.log(d/(dbh*shape(z)))
        mid = np.median(logratio)
        keep = abs(logratio-mid)<max(.17,4*np.median(abs(logratio-mid)))
        if keep.sum()>=4:
            z,d,q,logratio = z[keep],d[keep],q[keep],logratio[keep]
            # The baseline can still be sound when only the profile is wrong.
            # Verify against the new path before replacing a supported estimate.
            discrepancy = float(np.median(abs(np.interp(z,heights,np.asarray(curve)[:,1])-d)))
            info['path_gap_m'] = discrepancy
            if good>=model['min_good'] and discrepancy<=max(model['gap'],.06*dbh):
                info.update(flag=True,reason='conflict_confirmed_base',good=good,gap_m=gap,
                            prior_dbh_m=dbh,path_n=len(path))
                return curve,info
            strength = min(.98,q.sum()/5.) * min(1.,.48*H/z[0])
            center = np.median(logratio)*strength
            delta = heights[:,None]-z
            weights = np.exp(-.5*(delta/.61)**2)*q
            local = weights@(logratio-center)/(weights.sum(axis=1)+.06)
            diam *= np.exp(center+local)
            route = 'relocated'
    diam = np.minimum.accumulate(np.clip(diam,0.,1.))
    diam[heights>=H] = 0.
    result = [(h,float(v)) for (h,_),v in zip(curve,diam)]
    info.update(flag=True,reason=('low_support' if good<model['min_good'] else 'conflict')+'_'+route,
                changed=bool(np.any(diam!=np.asarray(curve)[:,1])),good=good,gap_m=gap,
                prior_dbh_m=dbh,path_n=len(path))
    return result,info
