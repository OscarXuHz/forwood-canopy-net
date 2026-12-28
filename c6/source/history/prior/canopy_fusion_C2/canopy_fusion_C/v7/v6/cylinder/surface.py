import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from centre import original_centres

def components(xyz,step):
    # Replace occupied cells by their centroids. An undirected 3-D proximity graph.
    grid=np.floor(xyz/step).astype(np.int64)
    code=((grid[:,2]*1024+grid[:,1])*1024+grid[:,0])
    _,idx,count=np.unique(code,return_inverse=True,return_counts=True)
    idx=idx.ravel()
    p=np.column_stack([np.bincount(idx,weights=v)/count for v in xyz.T])
    pairs=cKDTree(p).query_pairs(step*2.05,output_type='ndarray')
    adj=coo_matrix((np.ones(len(pairs),np.uint8),pairs.T),shape=(len(p),len(p))).tocsr()
    n,lab=connected_components(adj,directed=False)
    order=np.argsort(lab,kind='stable')
    ends=np.r_[0,np.cumsum(np.bincount(lab))]
    for i in np.flatnonzero((np.diff(ends)>=3)&(np.diff(ends)<=1800)):
        q=order[ends[i]:ends[i+1]]
        yield p[q],count[q]
def branches(a,t,axes,H,no):
    z=a[:,2]
    x,y=[a[:,j]-np.interp(z,t[:,0],axes[:,j]) for j in range(2)]
    d=np.hypot(x,y)-np.interp(z,t[:,0],t[:,1])
    keep=(d>=.03)&(d<.80)&(z>.25)
    cloud=np.column_stack([x[keep],y[keep],z[keep]])
    ds=d[keep];out=[]
    for low,high,step in [(.03,.15,.012),(.06,.33,.016),(.15,.8,.023)]:
        part=cloud[(ds>=low)&(ds<high)]
        if len(part)<5:continue
        for p,cnt in components(part,step*(1.6 if no else 1)):
            n=int(cnt.sum())
            if n<5:continue
            dr=np.hypot(p[:,0],p[:,1])-np.interp(p[:,2],t[:,0],t[:,1])
            near=dr.min();span=dr.max()-near
            if span<.022 or near>.32 or span<near*.23:continue
            sel=dr<=near+.245
            if sel.sum()<3:continue
            p=p[sel];dr=dr[sel];span=dr.max()-near
            if span<.022 or np.ptp(p[:,2])>.55:continue
            centered=p-p.mean(0)
            eig,V=np.linalg.eigh(centered.T@centered)
            linear=1-eig[1]/max(eig[2],1e-10)
            if linear<.42 or abs(V[2,2])>.94:continue
            # Fit xyz against distance from the local surface. Intercept gives
            # the attachment on the straightened stem. Cap leverage of clutter.
            w=np.sqrt(np.minimum(cnt[sel],6))/(1+((dr-near)/.155)**2)
            A=np.column_stack([np.ones(len(p)),dr])
            obs=p-p.mean(0)
            weights=w
            for _ in range(3):
                B=A.T*weights
                coef=np.linalg.solve(B@A+np.diag([1e-10,2.e-5]),B@obs)
                err=np.linalg.norm(obs-A@coef,axis=1)
                weights=w/np.maximum(1.,err/.018)
            u,v,h=coef[0]+p.mean(0)
            if not (.3<h<H) or abs(coef[1,2])>2.3 or np.linalg.norm(coef[1,:2])>2.0:continue
            width=np.sqrt(err**2@weights/weights.sum())
            if width>.053:continue
            radius=np.interp(h,t[:,0],t[:,1])
            if abs(np.hypot(u,v)-radius)>.05+.35*near:continue
            angle=int((np.arctan2(v,u)%(2*np.pi))*36/np.pi)%72
            weight=(.45+.55*linear)*min(1.,.28+span/.15)*min(1.,.35+n/36)*np.exp(-max(0.,near-.04)/.23)/(1+(width/.035)**2)
            out.append((float(weight),int(h*100),angle))
    return out
def build(a,no):
    a[:,:2]-=a[:,:2].mean(0)
    H=max(2.,a[:,2].max()); n=len(np.arange(0,H+.02,.01))-1
    t,axis=original_centres(a,H,no)
    z=a[:,2]
    x,y=[a[:,j]-np.interp(z,t[:,0],axis[:,j]) for j in range(2)]
    r=np.hypot(x,y)-np.interp(z,t[:,0],t[:,1])
    b=np.floor((np.arctan2(y,x)%(2*np.pi))*36/np.pi).astype(int)%72
    i=np.floor(z*100).astype(int)
    def count(mask,h=i):
        m=mask&(h>=0)&(h<n)
        return np.bincount(h[m]*72+b[m],minlength=n*72).reshape(n,72).astype('f')
    bands=[count((r>=lo)&(r<hi)) for lo,hi in zip([0,.03,.08,.2,.4],[.03,.08,.2,.4,.8])]
    face=count(abs(r)<.02)
    total=count(abs(r)<.8)
    votes=np.zeros((n,72),np.float32)
    blocked=np.zeros_like(votes,dtype=bool)
    for w,i,j in sorted(branches(a,t,axis,H,no),reverse=True):
        if not blocked[i,j]:
            votes[i,j]=w
            blocked[max(0,i-5):i+6,(np.arange(j-2,j+3)%72)]=True

    # Sum three adjacent original sectors to form one 15-degree sector.
    layers=np.stack(bands+[face,total,np.zeros_like(face)])
    out=np.add.reduceat(layers,np.arange(0,72,3),axis=2)
    out[5]=out[5]>0
    np.log1p(out[:5],out=out[:5])
    np.log1p(out[6:],out=out[6:])
    out[7]=np.log1p(votes.reshape(n,24,3).sum(2))
    assert np.isfinite(out).all() and out.shape==(8,n,24)
    return out
