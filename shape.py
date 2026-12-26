from sparse import *
from scipy.ndimage import gaussian_filter1d

def design(R,T,s,mode):
    z,base,x,H=(profile2 if s=='NO' else make)(R,T)
    a=z/H
    b=(1-a).clip(0)**.7
    h,v,w,conf,n,inside,good,pts,slope=T.T
    def smooth(y):return np.interp(z,h,gaussian_filter1d(y,5))
    if mode in ['extended','weighted']:
        lower=(h>1)&(h<H*.30)
        d=2*v/(1-h/H).clip(.01)**.7
        lo=np.median(d[lower])
        prior=lo*b
        signed=base-prior
        alpha=smooth(conf*good)
        q0=smooth(np.log1p(n))
        q1=smooth(np.log1p(inside))
        hist=R[1]
        crown=np.log1p(hist[2:].sum(axis=0))
        cover=np.interp(z,np.arange(len(crown))*.01,gaussian_filter1d(crown,60))
        raw=np.array(R[0])[:,1]
        gap=raw-base
        local=base-gaussian_filter1d(base,1.2)
        features=[prior,prior*a,prior*a*a,signed,abs(signed),signed*alpha,gap*alpha,abs(gap),
            gap*b,alpha,q0,q1,cover,cover*gap,cover*signed,local,local*alpha,local*cover,
            signed*b,base*a,base*a*a,base*base,base*H,b/(z+.3),np.exp(-z)*base,
            np.maximum(0,a-.4)**2,np.maximum(0,a-.65)**2]
        if s=='NO':
            base=.65*base+.35*raw
        x=np.column_stack([x,*features])
    return z,base,x,H


def model_for(train,data,feat,penalty,mode):
    X=np.vstack([feat[k][2] for k in train])
    y=[]
    for k in train:
        z,base,_,_=feat[k]
        y.extend([np.nan if (v:=interpolate(data.stems[k],t)) is None else v-d for t,d in zip(z,base)])
    y=np.array(y)
    if mode!='weighted':return fit(X,y,penalty)
    mask=np.isfinite(y)
    X,y=X[mask],y[mask]
    mu=X.mean(0)
    sd=X.std(0).clip(.00001)
    a=((X-mu)/sd).clip(-5,5)
    w=np.ones(len(y))
    for _ in range(3):
        mean=np.average(y,weights=w)
        coef=np.linalg.solve(a.T@(a*w[:,None])+len(a)*penalty*np.eye(a.shape[1]),a.T@((y-mean)*w))
        w=1/np.maximum(1,abs(a@coef+mean-y)/.015)
    return lambda X:mean+((X-mu)/sd).clip(-5,5)@coef


def apply_model(model,feat):
    z,base,x,H=feat
    d=np.maximum(0,base+model(x).clip(-.09,.09))
    d[z>=H]=0
    # 用相邻上下截面的平均值减少单个截面噪声
    smooth=gaussian_filter1d(d,.78,mode='nearest')
    sm=d.copy()
    sm[2:]=smooth[2:]
    mono=.5*(np.minimum.accumulate(sm)+np.maximum.accumulate(sm[::-1])[::-1])
    return list(zip(z,mono))


