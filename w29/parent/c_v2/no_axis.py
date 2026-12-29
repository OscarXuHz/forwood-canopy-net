import numpy as np
from .track import vote
def refine(p,lv,ax,Rz,s,b,cut,w0=.6,it=6):
    """轴线节点每 0.5 米一个；每节点用 ±w0 米内的点，固定半径 s*R+b，Tukey 求圆心，再沿高度平滑。"""
    z=p[:,2]
    for _ in range(it):
        cx=np.interp(z,lv,ax[:,0]); cy=np.interp(z,lv,ax[:,1]); dx,dy=p[:,0]-cx,p[:,1]-cy; q=np.hypot(dx,dy)+1e-9; e=q-(s*Rz(z)+b); w=np.clip(1-(e/cut)**2,0,None)**2
        ux,uy=dx/q,dy/q; n=len(lv); H=np.zeros((2*n,2*n)); g=np.zeros(2*n); t=np.clip((z-lv[0])/(lv[1]-lv[0]),0,n-1-1e-6); i=t.astype(int); f=t-i
        for a,ka in ((1-f,i),(f,i+1)):
            for (u,o) in ((ux,0),(uy,1)):
                np.add.at(g,2*ka+o,w*a*u*e)
                for bb,kb in ((1-f,i),(f,i+1)):
                    for (v,o2) in ((ux,0),(uy,1)): np.add.at(H,(2*ka+o,2*kb+o2),w*a*bb*u*v)
        # 二阶平滑：保持轴线接近直的
        D=np.zeros((n-2,n)); r=np.arange(n-2); D[r,r]=1; D[r,r+1]=-2; D[r,r+2]=1; S=D.T@D; lam=.02*w.sum()/n*20
        A=np.r_[ax[:,0],ax[:,1]]
        for o in (0,1): idx=2*np.arange(n)+o; H[np.ix_(idx,idx)]+=lam*S+1e-6*np.eye(n); g[idx]-=lam*S@ax[:,o]
        d=np.linalg.solve(H,g); d=np.clip(d,-.05,.05); ax=ax+np.c_[d[0::2],d[1::2]]
        if abs(d).max()<2e-4: break
    return ax
def axis(a,pz,pd_):
    z=a[:,2]; Rz=lambda q:np.interp(q,pz,pd_)/2; top=pz[pd_>0].max(); lo,hi=.6,.85*top; C=[]
    for q in np.arange(1,min(12,hi),.5):
        m=abs(z-q)<.4; x,y=a[m,0],a[m,1]
        if m.sum()<20: continue
        for k,c in enumerate(vote(x,y,Rz(q))):
            e=abs(np.hypot(x-c[0],y-c[1])-Rz(q))<.025; ins=np.hypot(x-c[0],y-c[1])<Rz(q)-.04; C.append((q,c[0],c[1],e.sum()/(np.sqrt(m.sum()))-.5*ins.sum()/np.sqrt(m.sum())))
    C=np.array(C); best=None
    for q,x,y,s in C:
        for q2,x2,y2,s2 in C[(C[:,0]>q+3)&(C[:,0]<q+9)]:
            vx,vy=(x2-x)/(q2-q),(y2-y)/(q2-q)
            if np.hypot(vx,vy)>.12: continue
            d=np.hypot(C[:,1]-x-vx*(C[:,0]-q),C[:,2]-y-vy*(C[:,0]-q))<.06; sc=sum(C[d&(C[:,0]==h),3].max() for h in np.unique(C[d,0]))
            if best is None or sc>best[0]: best=(sc,q,x,y,vx,vy,len(np.unique(C[d,0])))
    if best is None: return None
    _,q,x,y,vx,vy,ns=best; lv=np.arange(lo,hi+.5,.5); ax=np.c_[x+vx*(lv-q),y+vy*(lv-q)]
    # 从下往上逐段放开
    for upto in np.arange(6,hi+3,3):
        m=(z>lo)&(z<min(upto,hi)); p=a[m]; k=lv<=min(upto,hi)+.5
        if k.sum()<4: continue
        r=np.hypot(p[:,0]-np.interp(p[:,2],lv,ax[:,0]),p[:,1]-np.interp(p[:,2],lv,ax[:,1])); p=p[r<Rz(p[:,2])+.12]
        ax[k]=refine(p,lv[k],ax[k],Rz,1,0,.06); j=np.flatnonzero(k)[-1]
        if j+1<len(lv): sl=(ax[j]-ax[max(0,j-6)])/(lv[j]-lv[max(0,j-6)]); ax[j+1:]=ax[j]+sl*(lv[j+1:]-lv[j])[:,None]
    return lv,ax,ns,Rz,top
