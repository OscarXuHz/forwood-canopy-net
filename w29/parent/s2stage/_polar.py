"""单云。用反射重合找轴，沿整条候选直径轴记录点分布。无训练、标签或旧模型依赖。"""
import io
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.fft import rfft2, irfft2, next_fast_len, rfft, irfft

# 各候选在 1.3 m 的毫米尺度，保持完整横轴，随高度转换为物理直径。
SCALE = np.arange(40, 680, 8, dtype=np.float64)
N = len(SCALE)
SECT = 32

def read_laz(data, src):
    import laspy
    a = laspy.read(io.BytesIO(data), laz_backend=laspy.LazBackend.Lazrs)
    p = np.empty((len(a),4),dtype=np.float64)
    p[:,:3] = a.xyz
    p[:,3] = 1.
    if src=='NO':
        p[:,3] = np.clip((np.asarray(a.intensity,dtype=float)-22000)/11000,-1,1)
        p[:,3] += .18 * np.where(a.return_number==a.number_of_returns,1.,-1.)
    del a
    return p

def slab(p,z,w):
    i,j = np.searchsorted(p[:,2],(z-w,z+w))
    return p[i:j]

def startpoint(p,H,src,tip):
    # 低段垂直出现次数饱和计权。大幅面截取完整的 FI 用取景范围弱约束。
    lo,hi = p[:,:2].min(0),p[:,:2].max(0)
    mid,span=(lo+hi)*.5,hi-lo
    cut = slab(p,2.27,1.83)
    if len(cut)<18:
        cut = slab(p,H*.24,H*.22)
    if len(cut)<10:
        return mid
    res=.04
    n=np.clip(np.ceil(span/res).astype(int)+1,4,600)
    ij = np.floor((cut[:,:2]-lo)/res).astype(int).clip(0,n-1)
    code = ij[:,0]*n[1]+ij[:,1]
    a= np.bincount(code,minlength=n.prod()).reshape(n)
    vert = np.unique(code*128+np.clip(np.floor(cut[:,2]*5).astype(int),0,127))//128
    b= np.bincount(vert,minlength=n.prod()).reshape(n)
    u = .63*np.log1p(a) + 1.3*b**.72
    sm = gaussian_filter(u, .185/res, mode='constant')
    xx,yy = np.indices(tuple(n))
    coords = np.stack([xx,yy],-1)*res+lo+.5*res
    score = sm*np.exp(-.5*((coords-tip)**2).sum(2)/1.45**2)
    if src=='FI':
        known=np.clip((span-5.24)/.62,0.,1.)
        score *= np.exp(-.5*((coords-mid)**2*known).sum(2)/.215**2)
    k = np.unravel_index(np.argmax(score),tuple(n))
    return coords[k].copy()

def symmetry(p,z,c,velocity,step,half,sd,span):
    """找投影质量成对反射后最重合的平移。对径长只作权重，不解半径。"""
    a=slab(p,z,half)
    if len(a)<10:
        return np.zeros(2),0.
    xy = a[:,:2]-c-(a[:,2:3]-z)*velocity
    keep=(np.abs(xy)<span).all(1)
    xy=xy[keep]
    if len(xy)<10:
        return np.zeros(2),0.
    m=int(np.ceil(span/step))
    size=2*m+1
    idx = np.rint(xy/step).astype(int)+m
    counts = np.bincount(idx[:,0]*size+idx[:,1], minlength=size*size).reshape(size,size)
    grid = np.arange(-m,m+1)*step
    x,y=grid[:,None],grid[None,:]
    r2=x*x+y*y
    # 限制邻木和枝条影响，压低同侧密簇自匹配。
    w=np.log1p(counts)
    w*=np.exp(-1.85*(r2/span**2)**2)
    w=gaussian_filter(w,.72,mode='constant')
    L=next_fast_len(2*size-1,real=True)
    f,fx,fy,f2=rfft2(np.stack([w,w*x,w*y,w*r2]),s=(L,L))
    ac=irfft2(2*(f2*f-fx*fx-fy*fy)+.0016*f*f,s=(L,L))
    k=min(2*m,max(3,int(np.ceil(5.4*sd/step))))
    ac=ac[2*m-k:2*m+k+1,2*m-k:2*m+k+1]
    band=ac-.78*gaussian_filter(ac,max(2.,.043/step))
    g=np.arange(-k,k+1)*step*.5
    score=band*np.exp(-.5*(g[:,None]**2+g[None,:]**2)/sd**2)
    i,j=np.unravel_index(np.argmax(score),score.shape)
    sel=np.s_[max(i-1,0):i+2,max(j-1,0):j+2]
    v=np.maximum(0.,score[sel]-.58*score[i,j])
    if v.sum()<1e-14:
        return np.zeros(2),0.
    dx=(g[:,None]+np.zeros_like(g)[None,:])[sel]
    off=np.array([(v*dx).sum(),(v*(g[None,:]+np.zeros_like(g)[:,None])[sel]).sum()])/v.sum()
    strength=score[i,j]/max(np.sum(w*w*(4*r2+.0016)),1.e-10)
    return off,float(np.clip(strength,0,1)*min(1.,len(xy)/75))

def centers(p,H,src):
    no=src=='NO'
    z=np.arange(.6,H,.4)
    tip=np.median(slab(p,H,.52)[:,:2],axis=0)
    start=startpoint(p,H,src,tip)
    D=np.diff(np.eye(len(z)),axis=0)
    J=np.diff(D,axis=0)
    ans=np.zeros((len(z),2))
    w=np.zeros(len(z))
    c=start
    v=np.zeros(2)
    for i,t in enumerate(z):
        if i:
            c=ans[i-1]+v*.4
            c+=np.clip((tip-c)*.017/max(1.,H-t),-.008,.008)
        offset,quality=symmetry(p,t,c,v,.016 if no else .012,.81 if no else .29,
                        .098 if i==0 else (.058 if i<4 else .036),.46-.245*t/H)
        w[i]=min(1.,quality/(.064 if no else .17))
        ans[i]=c+offset*(.25+.75*w[i])
        if i:
            v=np.clip(.63*v+.37*(ans[i]-ans[i-1])/.4,-.10,.10)
    initial=ans.copy()
    for it in range(4):
        base= .004+.06*(z/H)**4
        tipweight=np.exp(-(H-z)/(.64 if no else .38))*.22
        smoothing=(2.5 if no else .77)*(J.T@J)+(.12 if no else .04)*(D.T@D)
        anchor=initial*(1-(z/H)[:,None]**6)+tip*(z/H)[:,None]**6
        C=np.linalg.solve(np.diag(w+base+tipweight)+smoothing,
                   ans*w[:,None]+base[:,None]*anchor+tip*tipweight[:,None])
        if it==3:
            break
        v=np.gradient(C,axis=0)/.4
        for i,t in enumerate(z):
            step=([.014,.012,.010] if no else [.010,.007,.006])[it]
            half=([1.04,.91,.83] if no else [.42,.32,.25])[it]
            sd=([.047,.027,.017] if no else [.034,.017,.010])[it]
            offset,q=symmetry(p,t,C[i],v[i],step,half,sd,(.415-.245*t/H)+(.045 if no else 0.))
            ans[i]=C[i]+offset
            w[i]=min(1.,q/(.082 if no else .23))**1.45
    return z,C,w,start,tip

def shape(z,H):
    # 固定削度只定义候选轴的坐标，取自本项目 Stem2 的先验形状。
    def f(h):
        t=np.clip(h/H,0,1)
        return (1-t)**.80*(1+.155*np.sin(np.pi*t)**2)*(1+.235*np.exp(-h/.65))
    return np.maximum(.007, f(z)/f(1.3))

def table(r,a,weights):
    # 2 mm 半径分辨率，线性分箱。角方向用等宽扇区。
    u=r*500.
    j=u.astype(int)
    f=u-j
    n=224
    ix=a*n+j
    return (np.bincount(ix,weights=weights*(1.-f),minlength=n*SECT)+
            np.bincount(ix+1,weights=weights*f,minlength=n*SECT)).reshape(SECT,n)

def spectrum(r,a,val,w,no,dx):
    # 角度饱和占用、背景、正反方位共现、对径弦长分布和回波。
    cnt=table(r,a,w)
    tone=table(r,a,w*val)
    sig=2.5 if no else 1.05
    sat=gaussian_filter1d(cnt,sig,axis=1,mode='constant')
    bg=gaussian_filter1d(sat,8.5 if no else 5.,axis=1,mode='constant')
    occ=1.-np.exp(-sat/(.16 if no else .89))
    front,back=occ[:16],occ[16:]
    # 对向射线卷积保留所有可能的 r1+r2，缓解轴不居中的误差。
    angle=cnt/(np.sum(cnt,1)[:,None]+(3 if no else 14))**.87
    fu=rfft(angle,n=448)
    chord=irfft((fu[:16]*fu[16:]).mean(0),n=448)
    chord=gaussian_filter1d(np.clip(chord,0,None),sig*1.35,mode='constant')
    total=sat.sum(0)
    color=gaussian_filter1d(tone.sum(0),sig,mode='constant')
    support=(sat/(sat.sum(1)[:,None]+(1 if no else 7))**.88).sum(0)
    out=[]
    for v in (np.log1p(total)/4., occ.mean(0)*1.45, np.sqrt(front*back).mean(0)*1.6,
              np.log1p(support*2.)*.62, np.log((.4+total)/(.4+bg.sum(0)))*.60,
              np.log1p(np.cumsum(total))/7.,color/(2.+total) if no else total*0):
        out.append(np.interp(dx/4,np.arange(len(v)),v))
    out.append(np.interp(dx/2,np.arange(len(chord)),np.log1p(chord*(430 if no else 65))*.72))
    return np.stack(out,-1)

def thin_profile(d,t,diameters,src):
    """对所有候选同时求上下多层的条件中位数，无单值预估或参考坐标。"""
    if src=='FI':
        spacing,extent,half,width=.025,24,.045,35.
    elif src=='SE':
        spacing,extent,half,width=.10,3,.225,30.
    else:
        spacing,extent,half,width=.20,3,.68,72.
    acc=np.zeros_like(diameters)
    core=np.zeros_like(diameters)
    wsum=np.zeros_like(diameters)
    for j in range(-extent,extent+1):
        z0=j*spacing
        v=np.sort(d[np.abs(t-z0)<=half])
        if len(v)<3:
            continue
        l=np.searchsorted(v,diameters-width)
        r=np.searchsorted(v,diameters+width)
        ok=r-l>=3
        if not ok.any():
            continue
        middle=(l[ok]+r[ok]-1)
        med=.5*(v[middle//2]+v[(middle+1)//2])
        weight=np.minimum(1.,(r[ok]-l[ok])/(8 if src=='NO' else 22))
        weight*=1.-.56*(j/(extent+1))**2
        shift=(med-diameters[ok])/width
        acc[ok]+=weight*shift
        core[ok]+=weight*np.exp(-.5*(shift/.30)**2)
        wsum[ok]+=weight
    return np.stack([acc/(1.+wsum),core/(1.+wsum)],-1)

def extract(p,src):
    assert p.ndim==2 and p.shape[1]==4 and src in ('FI','NO','SE') and np.isfinite(p).all()
    p=p[np.argsort(p[:,2],kind='stable')]
    n=min(len(p),max(120,int(len(p)*.001)))
    gaps=np.flatnonzero(np.diff(p[-n:,2])>1.15)
    if len(gaps):
        p=p[:len(p)-n+gaps[0]+1]
    H=p[-1,2]
    assert H>3
    zz,C,q,start,tip=centers(p,H,src)
    no=src=='NO'
    z=np.r_[.6,1.,1.3,np.arange(2.,H,.5)]
    f=shape(z,H)
    grid=SCALE[None,:]*f[:,None]
    axisq=np.interp(z,zz,q)
    windows=(.44,1.24) if no else ((.085,.42) if src=='FI' else (.205,.38))
    X=np.zeros((len(z),N,16))
    counts=np.zeros((len(z),2))
    thin=np.zeros((len(z),N,2))
    for i,h in enumerate(z):
        a=slab(p,h,1.29 if no else .66)
        xy=a[:,:2]-np.stack([np.interp(a[:,2],zz,u) for u in C.T],-1)
        r=np.hypot(xy[:,0],xy[:,1])
        dt=abs(a[:,2]-h)
        mask=r<.442
        thin[i]=thin_profile(r[mask]*2000.,a[mask,2]-h,grid[i],src)
        ang=(np.arctan2(xy[:,1],xy[:,0])*(SECT/(2*np.pi))%SECT).astype(int)%SECT
        for j,half in enumerate(windows):
            take=mask&(dt<half)
            counts[i,j]=take.sum()
            if not take.any():
                continue
            w=(1.-.65*(dt[take]/half)**2)
            X[i,:,j*8:j*8+8]=spectrum(r[take],ang[take],a[take,3],w,no,grid[i])
    # 全部低段列作为全树上下文，邻域均值只在单树有效行上计算。
    direct=(X[:,:,1]+X[:,:,9])*.21+(X[:,:,2]+X[:,:,10])*.17+(X[:,:,7]+X[:,:,15])*.12
    basal=(z>=1)&(z<=min(.29*H,6.6))
    L=np.average(direct[basal],axis=0,weights=(.32+axisq[basal]))
    L/=max(.10,L.max())
    broad=gaussian_filter1d(L,3.8)
    broad/=max(.10,broad.max())
    near=gaussian_filter(direct,(1.5,1.1))
    far=gaussian_filter(direct,(4.,2.7))
    position=(SCALE[None,:]-300)/200.
    ctx=np.column_stack((f,z/H,np.exp(-z/1.8),np.full_like(z,(H-24)/10),np.full_like(z,float(no)),
                   np.full_like(z,float(src=='SE')),axisq,np.log1p(counts[:,1])/9.))
    B=np.broadcast_to(ctx[:,None,:],(len(z),N,ctx.shape[1]))
    add=np.stack(np.broadcast_arrays(near,far,L,broad,position,grid/360.),-1)
    X=np.ascontiguousarray(np.concatenate([X,add,B,thin],-1),dtype='f')
    assert np.isfinite(X).all() and X.shape==(len(z),N,32)
    return dict(x=X,z=z,H=np.array(H),f=f,axis_z=zz,axis=C,quality=q,start=start,tip=tip)
