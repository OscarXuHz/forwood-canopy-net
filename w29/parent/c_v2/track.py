import numpy as np
STEP=.02; DZ=.1
def fit(x,y,c,R,cut,it=25):
    cx,cy=c
    for _ in range(it):
        dx,dy=x-cx,y-cy; q=np.hypot(dx,dy)+1e-9; e=q-R; w=np.clip(1-(e/cut)**2,0,None)**2
        if (w>0).sum()<15: return None
        # 方位均衡：点多的方位不主导
        s=((np.arctan2(dy,dx)+np.pi)/(2*np.pi)*36).astype(int)%36; n=np.bincount(s,w,36); w=w/np.sqrt(n[s]+1)
        ux,uy=dx/q,dy/q; A=np.array([[(w*ux*ux).sum(),(w*ux*uy).sum()],[(w*ux*uy).sum(),(w*uy*uy).sum()]]); A+=np.eye(2)*(.02*np.trace(A)+1e-9)
        d=np.linalg.solve(A,[(w*ux*e).sum(),(w*uy*e).sum()]); cx+=d[0]; cy+=d[1]
        if abs(d).max()<1e-5: break
    dx,dy=x-cx,y-cy; e=np.hypot(dx,dy)-R; k=abs(e)<cut*.6; s=((np.arctan2(dy[k],dx[k])+np.pi)/(2*np.pi)*36).astype(int)%36
    ins=(e<-cut).sum(); sec=int((np.bincount(s,minlength=36)>=2).sum())
    return cx,cy,sec,k.sum()/(k.sum()+2*ins+1)
def vote(x,y,R):
    g=.02; x0,y0=x.min()-R-.1,y.min()-R-.1; nx,ny=int((x.max()+R+.1-x0)/g)+2,int((y.max()+R+.1-y0)/g)+2
    # 先按 2 厘米格去重，避免近处密点占便宜
    u=np.unique(np.c_[(x/g).astype(int),(y/g).astype(int)],axis=0)*g+g/2
    th=np.arange(90)*2*np.pi/90; X=((u[:,0][:,None]+R*np.cos(th)-x0)/g).astype(int).ravel(); Y=((u[:,1][:,None]+R*np.sin(th)-y0)/g).astype(int).ravel()
    H=np.bincount(X*ny+Y,minlength=nx*ny).reshape(nx,ny).astype(float); H=H+np.roll(H,1,0)+np.roll(H,-1,0); H=H+np.roll(H,1,1)+np.roll(H,-1,1); out=[]
    for _ in range(4):
        i,j=np.unravel_index(np.argmax(H),H.shape); out.append((x0+(i+.5)*g,y0+(j+.5)*g)); H[max(0,i-5):i+6,max(0,j-5):j+6]=0
    return out
def track(a,pz,pd_,seed=0):
    """a 按 z 排好；返回 zz, 轴 x,y, 中位直径, 方位中位直径, 方位数, 轴质量（直径单位毫米）。"""
    rng=np.random.default_rng(seed); z=a[:,2]; Rz=lambda q:np.interp(q,pz,pd_)/2
    def slab(q,h,m=4000):
        l,u=np.searchsorted(z,[q-h,q+h]); i=np.arange(l,u) if u-l<=m else np.sort(rng.choice(np.arange(l,u),m,False)); return a[i,0],a[i,1]
    cand=[]
    for q in np.arange(1.0,5.01,.25):
        x,y=slab(q,.06)
        if len(x)<60: continue
        R=Rz(q); cut=max(.02,.15*R)
        for c in vote(x,y,R):
            f=fit(x,y,c,R,cut)
            if f and f[2]>=9: cand.append((q,f[0],f[1],f[2]*f[3]))
    if not cand: return None
    C=np.array(cand); sc=[]
    for q,x,y,s in C:
        d=np.hypot(C[:,1]-x,C[:,2]-y)<.04+.04*abs(C[:,0]-q); t=0
        for v in np.unique(C[d,0]): t+=C[d&(C[:,0]==v),3].max()
        sc.append(t+.01*s)
    b=C[int(np.argmax(sc))]; top=min(z[-1],pz[-1]+1); lv=np.arange(.1,top,DZ); P=np.full((len(lv),4),np.nan); s0=int(np.argmin(abs(lv-b[0])))
    def walk(rngi,hist):
        miss=0
        for i in rngi:
            h=np.array(hist[-15:]); dz=lv[i]-h[:,0]
            if len(h)>=5:
                w=np.sqrt(h[:,3]+.05); A=np.c_[np.ones(len(h)),h[:,0]-lv[i]]*w[:,None]; A=np.r_[A,[[0,.6]]]
                p=[np.linalg.lstsq(A,np.r_[h[:,k]*w,0],rcond=None)[0][0] for k in (1,2)]
            else: p=h[-1,1:3]
            R=Rz(lv[i]); cut=max(.018,.18*R); x,y=slab(lv[i],.08); m=(abs(x-p[0])<R+.2)&(abs(y-p[1])<R+.2); f=fit(x[m],y[m],p,R,cut) if m.sum()>=30 else None
            if f and f[2]>=8 and np.hypot(f[0]-p[0],f[1]-p[1])<min(.06,.02+.01*miss+.25*R): P[i]=(f[0],f[1],f[2]/36*f[3],1); hist.append((lv[i],f[0],f[1],P[i,2])); miss=0
            else: miss+=1
            if miss>25: break
    h0=[(b[0],b[1],b[2],.5)]; walk(range(s0,len(lv)),h0); up=[h for h in h0[1:8]][::-1] or h0[:1]; walk(range(s0-1,-1,-1),up)
    ok=np.isfinite(P[:,0]); 
    if ok.sum()<8: return None
    L=lv[ok]; Q=P[ok]; ax=np.empty((len(lv),2))
    for i,q in enumerate(lv):
        bw=.5
        while True:
            w=np.clip(1-(abs(L-q)/bw)**3,0,None)**3*(Q[:,2]+.02)
            if (w>1e-4).sum()>=5 or bw>8: break
            bw*=1.4
        A=np.c_[np.ones(len(L)),L-q]*np.sqrt(w)[:,None]; A=np.r_[A,[[0,.05]]]
        for k in (0,1): ax[i,k]=np.linalg.lstsq(A,np.r_[Q[:,k]*np.sqrt(w),0],rcond=None)[0][0]
    m=(z>0)&(z<top); r=np.hypot(a[m,0]-np.interp(z[m],lv,ax[:,0]),a[m,1]-np.interp(z[m],lv,ax[:,1])); zm=z[m]; dx=a[m,0]-np.interp(zm,lv,ax[:,0]); dy=a[m,1]-np.interp(zm,lv,ax[:,1])
    R=Rz(zm); k=abs(r-R)<np.maximum(.025,.25*R); r,zm=r[k],zm[k]; sec=((np.arctan2(dy[k],dx[k])+np.pi)/(2*np.pi)*36).astype(int)%36
    zz=np.arange(0,top,STEP); S=np.full((len(zz),3),np.nan); lo=np.searchsorted(zm,zz-.04); hi=np.searchsorted(zm,zz+.04)
    for i,(l,u) in enumerate(zip(lo,hi)):
        if u-l<40: continue
        q=r[l:u]; e=np.median(q); g=abs(q-e)<max(.012,.12*e); q=q[g]; ss=sec[l:u][g]; o=np.argsort(ss,kind='stable'); ss=ss[o]; qq=q[o]; cutp=np.flatnonzero(np.diff(ss))+1
        v=[np.median(t) for t in np.split(qq,cutp) if len(t)>=3]
        S[i]=(2000*np.median(q),2000*np.mean(v) if v else np.nan,len(v))
    return dict(zz=zz,S=S,lv=lv,ax=ax,q=np.where(ok,P[:,2],0))
