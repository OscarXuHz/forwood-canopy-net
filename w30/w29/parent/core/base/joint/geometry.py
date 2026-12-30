"""从水平切片追踪主干圆心和半径，再统计树皮外侧的枝条信号。"""
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import find_peaks
from metrics import grid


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


def peaks(counts):
    signal = np.zeros(counts.shape[1])
    for row,w in zip(counts,[0,1,.7,.35,.12]):
        local = gaussian_filter1d(row.astype(float),2.1)
        background = gaussian_filter1d(local,19)
        signal += w*np.log((local+.05)/(background+.05))
    idx = find_peaks(signal,distance=11,height=.05)[0]
    return [float((i+.5)*.01) for i in idx if i>=60] or [1.3]
