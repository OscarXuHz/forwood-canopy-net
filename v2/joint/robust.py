from shape import *
from scipy.spatial.distance import cdist

def kernel(train,data,F,penalty,mode):
    X=np.vstack([F[k][2] for k in train])
    y=[]
    for k in train:
        z,base,_,_=F[k]
        y.extend([np.nan if (v:=interpolate(data.stems[k],t)) is None else v-d for t,d in zip(z,base)])
    y=np.array(y)
    keep=np.isfinite(y)
    X,y=X[keep],y[keep]
    mu,sd=X.mean(0),X.std(0).clip(.00001)
    transform=lambda x:((x-mu)/sd).clip(-4,4)
    x=transform(X)
    rng=np.random.default_rng(2026)
    centers=x[rng.choice(len(x),min(160,len(x)),replace=False)]
    def basis(a):
        v=cdist(a,centers,'sqeuclidean')/a.shape[1]
        return np.column_stack([a,np.exp(-v)*3,np.exp(-v*.2)*6])
    phi=basis(x)
    mean=phi.mean(0)
    phi-=mean
    w=np.linalg.solve(phi.T@phi+len(x)*penalty*np.eye(phi.shape[1]),phi.T@(y-y.mean()))
    return lambda X:y.mean()+(basis(transform(X))-mean)@w


def smooth(m,F,sigma):
    z,base,x,H=F
    raw=np.maximum(0,base+m(x).clip(-.1,.1))
    raw[z>=H]=0
    d=gaussian_filter1d(raw,sigma,mode='nearest')
    d[:2]=raw[:2]
    d[z>=H]=0
    return list(zip(z,np.minimum.accumulate(d)*.5+np.maximum.accumulate(d[::-1])[::-1]*.5))


