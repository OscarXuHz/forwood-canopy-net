"""仅从一棵树的 LAZ 提取高度坐标、支持和径向回波特征。"""
from io import BytesIO
import laspy
import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

CHANNELS = ('near6','near5','near56','faint4','rim4','spoke','far56')


def smooth(a, sigma):
    return gaussian_filter1d(a, sigma, mode='reflect', axis=0)


def cloud(raw):
    p = laspy.read(BytesIO(raw), laz_backend=laspy.LazBackend.Lazrs)
    x,y,z = p.xyz.T
    cat = np.asarray(p.classification)
    intensity = np.asarray(p.intensity,dtype=float)
    assert np.isfinite(p.xyz).all() and -0.5 <= z.min() <= 1 and 3 < z.max() < 50
    n = int(round(z.max()*100))+1
    idx = np.clip(np.rint(z*100).astype(int),0,n-1)
    a = cat==4
    assert np.sum(a) >= 100, 'NO axis requires class 4'
    def hist(m,w=None):
        return np.bincount(idx[m], weights=None if w is None else w[m],minlength=n).astype(float)
    def profile(var, mask, scale):
        c = hist(mask)
        s = smooth(c,scale)
        values = smooth(hist(mask,var),scale)/np.maximum(s,1.e-10)
        ok = np.where(s>0.01)[0]
        return np.interp(np.arange(n),ok,values[ok])
    cx,cy = [profile(v,a,55) for v in (x,y)]
    rr = np.hypot(x-cx[idx], y-cy[idx])
    inner = a & (rr <= .5)
    if inner.sum()>100:
        cx,cy = [profile(v,inner,45) for v in (x,y)]
    dx,dy = x-cx[idx], y-cy[idx]
    radius = np.hypot(dx,dy)
    wall = np.clip(.85*profile(np.minimum(radius,.42),a,85),.045,.35)
    d = radius-wall[idx]
    side = (cat==5)|(cat==6)
    m6,m5 = (cat==6)&(d<.48),(cat==5)&(d<.48)
    near = m6|m5
    faint = a & (intensity<np.percentile(intensity[a],30))
    rim = a & (d>.06)
    far = side & (d>=.48)&(d<1.15)
    # 同方位多个径向带相互支持。沿五种预定斜率反投影至树干边缘。
    sector = np.floor((np.arctan2(dy,dx)+np.pi)*(16/(2*np.pi))).astype(int)%16
    branch = (side|rim)&(d>=0)&(d<.80)
    proj=[]
    for slope in [-.6,-.3,0.,.3,.6]:
        pos = np.rint(100*(z[branch]-slope*d[branch])).astype(int)
        rad = (d[branch]/.20).astype(int).clip(0,3)
        key = (pos.clip(0,n-1)*16+sector[branch])*4+rad
        u = np.bincount(key,minlength=n*64).reshape(n,16,4).astype(float)
        u = uniform_filter1d(u,11,axis=0)*11
        u = 1-np.exp(-np.maximum(0,u)/2)
        proj.append(((u[:,:,0]+.5*u[:,:,1])*(u[:,:,1:].sum(2))).sum(1))
    proj=np.array(proj)
    counts=np.stack([hist(m) for m in [m6,m5,near,faint,rim,branch,far]],axis=1)
    curves=np.log1p(counts)
    curves[:,5]=np.log1p(proj.max(axis=0))
    extra=np.stack([hist(a),hist(a&(intensity>np.median(intensity[a]))),hist(a&(d<0)),
                    hist(a&(d>.12)),hist(near&(d<.22)),hist(near&(d>=.22)),
                    hist(side),hist(side&(intensity<np.median(intensity[a]))),
                    hist(a&(np.asarray(p.number_of_returns)>1)),*proj],axis=1)
    # 反射并保留整厘米网格；每层都有高度特征，直接回波支持另存。
    return dict(z=np.arange(n)/100, cx=cx, cy=cy, wall=wall, curves=curves,
                counts=counts,extra=extra,points=hist(np.ones_like(a)),H=float(z.max()))


def shift(m,k):
    return m[np.abs((np.arange(len(m))+k+len(m)-1)%(2*len(m)-2)-len(m)+1)]


def features(g):
    h = g['z']
    H = g['H']
    c = np.hstack((g['curves'],np.log1p(g['extra'])))
    # 先去掉缓慢的扫描密度变化，再按局部波动处理不同密度区间。
    coarse=smooth(c,65)
    local=[]
    for s, offsets in [(4,[-10,0,10]),(10,[-16,0,16]),(21,[0])]:
        residual=smooth(c,s)-coarse
        norm=np.sqrt(smooth(residual**2,85)+.025**2)
        signal=(residual/norm).clip(-3.5,3.5)
        local.extend(shift(signal,k) for k in offsets)
    # 非线性单侧加强多方位支持。慢变量限制自由度。
    peak=local[1][:,:7]
    local.extend([np.maximum(peak,0),peak[:,[0,1,2]]*peak[:,[4,4,5]]])
    height=[h/H,H/30,np.exp(-h/.5),np.exp(-h/2.),np.exp(-(H-h)/2.),g['wall']]
    height += [np.exp(-.5*((h-k)/w)**2) for k,w in [(0,.45),(.75,.38),(1.5,.5),(2.5,.8),(4.,1.2),(7.,2.),(11.,3.),(16.,4.)]]
    height += [np.exp(-.5*((h/H-k)/.16)**2) for k in [.2,.5,.8]]
    broad=np.column_stack([np.broadcast_to(v,h.shape) for v in height]+[coarse[:,[0,1,3,4,5,6,7]]])
    return np.column_stack(local),broad


def signature(g,refs):
    # 各树标准化差和未标准化支持率，使用同一组合法的成对平移位置。
    n=len(g['z'])
    j=np.rint(100*np.array(refs)).astype(int)
    j=j[(j>=100)&(j<=n-101)]
    assert len(j)>0
    delta=np.arange(16,72,5)
    offsets=np.r_[0,delta,-delta]
    ii=j[:,None]+offsets[None,:]
    channels=[]
    for s in (4,10):
        a=smooth(g['curves'],s)
        # 极低功率剖面以小正数下限保护
        scale=np.maximum(a[90:-90].std(0),1.e-8)
        for lag in (-10,0,10):
            trial=a[ii+lag].mean(0)
            channels.extend((trial[0]-trial[1:].mean(0))/scale)
    near=uniform_filter1d(g['counts'][:,2],11)*11
    value=near[ii]
    d=dict(n_eligible=len(j),true_near=float(value[:,0].mean()),null_near=float(value[:,1:].mean()),
           true_any=float((value[:,0]>.5).mean()),null_any=float((value[:,1:]>.5).mean()))
    return np.array(channels),d

