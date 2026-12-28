"""局部倾斜圆柱拟合。只按原始点云筛选观测，保留逐切片质量。"""
import numpy as np
from pathlib import Path
from dataset import Data
from geometry import circle
from metrics import source
import shutil,time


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


