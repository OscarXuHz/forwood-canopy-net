"""Conservative stem rescue. Import after nested, using only its joint geometry."""
import numpy as np
from metrics import source
from geometry import circle
from cylinder import refine

VERSION = "rescue-2"
_U = np.r_[np.arange(-.15, 0., .01), np.linspace(0.,1.,101)]
_U = np.unique(np.round(_U,5))

def _quality(r,t):
    z,v,_,q,_,_,ok,_,_ = np.asarray(t).T
    lo = (z>.7)&(z<min(6.,.4*r[2]))
    if not lo.any():
        return 0., 1.
    diff = abs(2*v[lo]-np.interp(z[lo],*np.asarray(r[0]).T))
    return float(np.mean((q[lo]>.3)&(ok[lo]>0))), float(np.median(diff))

def fit(train_ids,R,T,D):
    """Only records under train_ids are accessed. Returns plain JSON values."""
    ids = sorted(set(train_ids))
    prior = {}
    for s in ('FI','SE'):
        keys = [k for k in ids if source(k)==s]
        if not keys:
            continue
        hs,ds,tapers,stats = [],[],[],[]
        for k in keys:
            H = float(R[k][2])
            z,d = np.asarray(D[k],float).T
            dbh = float(np.interp(1.3,z,d))
            if not (H>2 and dbh>0):
                continue
            hs.append(H)
            ds.append(dbh)
            keep = z<H
            tapers.append(np.interp(1.3+_U*(H-1.3),np.r_[z[keep],H],np.r_[d[keep],0.])/dbh)
            stats.append(_quality(R[k],T[k]))
        if not hs:
            continue
        x,y = np.log(hs),np.log(ds)
        dx,dy = x[:,None]-x,y[:,None]-y
        use = dx>.05
        slope = float(np.clip(np.median(dy[use]/dx[use]),.4,2.)) if use.any() else 1.
        intercept = float(np.median(y-slope*x))
        spread = float(max(.11,1.4826*np.median(abs(y-intercept-slope*x))))
        good,gap = np.asarray(stats).T
        prior[s] = dict(n=len(hs), slope=slope, intercept=intercept, spread=spread,
                        lo=float(min(ds)*.72),hi=float(max(ds)*1.25),
                        min_good=float(.4*np.quantile(good,.05)),
                        gap=float(max(.018,3*np.quantile(gap,.95))),
                        taper=np.minimum.accumulate(np.median(tapers,axis=0)).tolist())
    return prior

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
