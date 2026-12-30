from fit import *
from calibrate import features


def profile2(R,tr):
    z,base,X,H=make(R,tr)
    h,v,w,c,n,inside,good,pts,tilt=tr.T
    b=np.clip((H-z)/(H-1.3),0,1.1)**.68
    t=z/H
    # 用两个独立跟踪器和树高限制下段异常圆。
    f=features(R)
    d=f[1]
    prior=X[:,1]
    low=(z>=1.2)&(z<min(7,H*.34))
    scale=H*.011
    root=np.median([d[1],np.median(d[low]/b[low]),X[0,2],scale])
    root=np.clip(root,H*.005,H*.018)
    a=np.clip(base,root*b-.07,root*b+.07)
    r=np.clip(d,root*b-.09,root*b+.09)
    # 联合两种观测和树形先验。
    ref=.35*a+.40*r+.25*root*b
    cols=[ref,root*b,a,r,X[:,26],X[:,26]*(a-r),a-r,root*t,root*b*t,root*b*t*t,
          d[1]*b,np.full_like(z,root),np.full_like(z,H),b,t,t*t,t**3,
          H*b,1/(z+.5),root/(z+.5),np.exp(-z),X[:,25],X[:,25]*b,
          X[:,23],X[:,23]*b,X[:,33],X[:,35],X[:,34],X[:,32]]
    return z,ref,np.column_stack(cols),H


