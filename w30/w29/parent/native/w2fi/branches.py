"""Recover separate shoots and propose whorls from the geometry of one scan."""
from .geometry import *
def continued(p,s):
    n=len(s)
    hist=np.zeros(((n+2)//3,48,25),np.float32)
    points=np.empty((len(p),4),np.float32)
    dll=lib('traces')
    m=dll.project(len(p),ptr(p.ctypes.data),n,ptr(s.ctypes.data),ptr(points.ctypes.data),ptr(hist.ctypes.data))
    assert 0<m<=len(p)
    # Local modes, with weak shrinkage toward the robust cylindrical guide in gaps.
    h=ndi.gaussian_filter(np.log1p(hist),[4.2,.80,1.1],mode=['nearest','wrap','nearest'])
    v=np.arange(-12,13,dtype=np.float32)
    h*=np.exp(-.5*(v/7.0)**2)
    centers=np.argmax(h,axis=2)[:,:,None]-12
    w=h*np.maximum(0.,1-np.abs(v-centers)/3)
    bias=.003*np.sum(w*v,axis=2)/(np.sum(w,axis=2)+.24)
    surf=np.ascontiguousarray(ndi.gaussian_filter(np.repeat(bias,3,axis=0)[:n],[4,.52],mode=['nearest','wrap']),np.float32)
    radial=np.zeros((n,48,10),np.float32)
    nodes=np.empty((max(125000,m//3),10),np.float32)
    r=dll.trace(m,ptr(points.ctypes.data),n,ptr(surf.ctypes.data),ptr(radial.ctypes.data),ptr(nodes.ctypes.data),len(nodes),ct.c_double(np.median(s[:,2])))
    if r<0:
        nodes=np.empty((-r,10),np.float32);radial.fill(0)
        r=dll.trace(m,ptr(points.ctypes.data),n,ptr(surf.ctypes.data),ptr(radial.ctypes.data),ptr(nodes.ctypes.data),len(nodes),ct.c_double(np.median(s[:,2])))
    assert 0<=r<=len(nodes)
    if r==0:
        # An empty trajectory set has no support, even for very sparse scans.
        nodes[0]=[0,0,0,0,.01,.01,0,0,0,0]
        r=1
    return radial,surf,nodes[:r].copy()
def wrap(x):
    return (x+np.pi)%(2*np.pi)-np.pi
def shoots(nodes,s,q,radial):
    t,k,z,a,r,d,sz,st,mass,cells=nodes.astype(float).T
    t=t.astype(int)
    start=np.flatnonzero(np.r_[True,np.diff(t)!=0])
    last=np.r_[start[1:],len(t)]-1
    def sums(x):return np.add.reduceat(x,start)
    # Robust, proximal line fit. A broad component has less leverage.
    dz=z-z[start][t]
    dt=wrap(a-a[start][t])*r
    dd=d-d[start][t]
    w=np.minimum(2.8,np.sqrt(mass))*np.exp(-dd/.090)/(1+sz/.025+st/.018)
    W=sums(w)
    def avg(x):return sums(w*x)/W
    uz=avg(dz);u=avg(dd)
    du=dd-u[t]
    slope=np.clip(avg(du*dz)/(.000042+avg(du*du)),-1.65,2.0)
    spread=np.sqrt(avg((dz-uz[t]-slope[t]*du)**2))
    turn=np.sqrt(avg(dt**2))
    support=last-start+1
    depth=d[last]
    length=depth-d[start]
    gap=(k[last]-k[start]+1)-support
    entry=d[start]
    near=(np.clip(.40-entry*3.3,0,.38)*z[start]+(1-np.clip(.40-entry*3.3,0,.38))*(z[start]+uz-slope*u))
    # Extrapolate to the local surface, discount long extrapolations through occlusion.
    root=near-slope*np.minimum(.102,entry)*np.minimum(1.,support/3.)
    angle=wrap(a[start]+avg(wrap(a-a[start][t]))*.38)
    ix=np.rint(root*100).astype(int).clip(0,len(q)-1)
    ia=(((angle/(2*np.pi)+.5)*48).astype(int))%48
    radius=s[ix,2]
    visibility=ndi.gaussian_filter(np.sum(radial[:,:,1:4],axis=2),[6,1.2],mode=['nearest','wrap'])[ix,ia]
    visible=visibility/(visibility+1)
    count=sums(mass)
    width=np.sqrt(avg(st**2+sz**2))
    robust=1./(1+(spread/.015)**2+(turn/.055)**2)
    continuous=np.clip((support-1)/3.5,0,1)
    long=np.clip(length/.105,0,1)
    tied=np.exp(-np.maximum(0,entry-.015)/(.042+.054*(1-visible)))
    dense=1.-np.exp(-count/6.)
    shape=1./(1+(width/.033)**2)
    power=(.13+.38*continuous+.22*long+.27*dense)*(.37+.63*robust)*(.46+.54*shape)*tied/(1.+.17*gap)
    # Hard negatives include detached singletons and isolated foliage. Preserve compact stubs.
    good=((support>=2)&(count>=3)&(entry<=.12))|((entry<.035)&(mass[start]>=4)&(cells[start]>=2))|((support>=4)&(entry<.18))
    # Isolated bark speckle and leaps through crown clutter are common. Insist on
    # multiple populated proximal layers or a compact, dense short stub.
    rich=sums((mass>=3).astype(float))
    proximal=sums(np.minimum(mass,18)*(d<=.078))
    power*= (.56+.44*np.clip(rich/3.,0,1))*(.59+.41*np.clip(proximal/24,0,1))
    power*=1./(1.+np.maximum(0,np.abs(slope)-1.05))
    short=(support<=2)&(entry<.020)&(depth>.012)&(count>=17)&(cells[start]>=3)&(width<.019)
    primary=(support>=3)&(entry<.075)&(count>=7)&(power>.305)
    hidden=(support>=4)&(visible<.65)&(entry<.14)&(count>=10)&(power>.116)&(spread<.018)
    good&=(root>=0)&(root<=len(q)/100)&(short|primary|hidden)
    keep=np.zeros(len(root),bool)
    used=[[] for _ in range(1+len(q)//3)]
    for i in np.argsort(-power,kind='stable'):
        if not good[i]:continue
        b=ix[i]//3
        collision=False
        for j in range(max(0,b-2),min(len(used),b+3)):
            for l in used[j]:
                if abs(root[i]-root[l])<.042 and abs(wrap(angle[i]-angle[l]))*(.022+radius[i])<.040:
                    collision=True;break
            if collision:break
        if not collision:keep[i]=True;used[b].append(i)
    out=dict(id=t[start],root=root,first=z[start],angle=angle,entry=entry,depth=depth,length=length,
             support=support,gap=gap,slope=slope,spread=spread,turn=turn,width=width,
             count=count,visible=visible,power=power,radius=radius,keep=keep,
             compact=shape,straight=robust,anchor=tied,axis=q[ix],rich=rich,proximal=proximal,short=short,hidden=hidden)
    return out
def whorls(b,n):
    # Candidate whorls are modes of root attachments, with a unique allocation per shoot.
    take=np.flatnonzero(b['keep'])
    z=b['root'][take]*100
    a=b['angle'][take]
    w=b['power'][take]**2.5
    grid=np.arange(n)
    kde=events(n,z,w,3.8)
    peaks=np.flatnonzero((ndi.maximum_filter1d(kde,15)==kde)&(kde>1e-5))
    assign=np.full(len(b['id']),-1,int)
    groups=[]
    if len(peaks):
        right=np.searchsorted(peaks,z).clip(0,len(peaks)-1)
        left=(right-1).clip(0)
        j=np.where(np.abs(peaks[left]-z)<np.abs(peaks[right]-z),left,right)
        ok=np.abs(peaks[j]-z)<=8.5
        for i in np.unique(j[ok]):
            mask=(j==i)&ok
            ids=take[mask]
            v=w[mask];x=z[mask];an=a[mask];p=b['power'][ids]
            avg=lambda vals: np.average(vals,weights=v)
            mean=avg(x);sd=np.sqrt(avg((x-mean)**2))
            diversity=1.-np.hypot(avg(np.cos(an)),avg(np.sin(an)))
            order=np.sort(p)[::-1]
            runner=order[1] if len(order)>1 else 0.
            third=order[2] if len(order)>2 else 0.
            force=(order[0]+runner*.88+third*.6)*(.65+.35*diversity)/(1+(sd/6.)**2)
            assign[ids]=len(groups)
            groups.append((mean,len(ids),p.sum(),order[0],runner,third,sd,diversity,
                           force,np.median(x),avg(b['slope'][ids]),avg(b['length'][ids]),avg(b['visible'][ids])))
    b['group']=assign
    return np.asarray(groups,float).reshape(-1,13)
def events(n,z,w,sigma):
    z=np.clip(z,0,n-1)
    base=z.astype(int)
    a=np.bincount(base,weights=w*(1-z+base),minlength=n)+np.bincount(np.minimum(n-1,base+1),weights=w*(z-base),minlength=n)
    return ndi.gaussian_filter1d(a,sigma,mode='constant')*(np.sqrt(2*np.pi)*sigma)
def geometry(p):
    s,q=center(p)
    radial,surf,nodes=continued(p,s)
    b=shoots(nodes,s,q,radial)
    groups=whorls(b,len(s))
    return s,q,radial,surf,nodes,b,groups
def pack(s,q,nodes,b,groups):
    return dict(axis=np.column_stack((s,q)).astype('f'),nodes=nodes,shoot_columns=np.array(list(b)),
                shoots=np.column_stack(list(b.values())).astype('f'),groups=groups.astype('f'))
