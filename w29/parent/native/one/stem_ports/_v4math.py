import numpy as np
from scipy.ndimage import gaussian_filter1d
GRID=np.r_[0.,.6,1.3,np.arange(2.,61.)]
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

def smooth(m,F,sigma):
    z,base,x,H=F
    raw=np.maximum(0,base+m(x).clip(-.1,.1))
    raw[z>=H]=0
    d=gaussian_filter1d(raw,sigma,mode='nearest')
    d[:2]=raw[:2]
    d[z>=H]=0
    return list(zip(z,np.minimum.accumulate(d)*.5+np.maximum.accumulate(d[::-1])[::-1]*.5))

def apply_residuals(keys,feat,models,no):
    predictions={k:[] for k in keys}
    for beta in models:
        for k in keys:
            q,b,A=feat[k]
            predictions[k].append(b+A@beta)
    for k in keys:
        q,b,A=feat[k]
        p=np.mean(predictions[k],0)
        # Suppress short upward jumps without forcing a hard cone.
        if len(q)>4:
            sm=gaussian_filter1d(p,.87 if no else .59,mode='nearest')
            p[3:-1]=sm[3:-1]
            p[2]=.78*p[2]+.22*sm[2]
        from scipy.optimize import isotonic_regression
        p[0]=max(p[0],p[1])
        p=isotonic_regression(p,increasing=False).x
        out=np.zeros(len(GRID))
        out[:len(q)]=np.clip(p,0,.9)
        yield k,out

