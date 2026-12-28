"""沿用首包树号和来源折，按树留出评估。"""
from pathlib import Path
import numpy as np
from metrics import source, SOURCES, stems, interpolate
from dataset import Data
from calibrate import fit
from scipy.ndimage import gaussian_filter1d,median_filter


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


