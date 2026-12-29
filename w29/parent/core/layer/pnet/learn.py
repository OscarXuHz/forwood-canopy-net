"""Small temporal residual network, explicit NumPy forward/backward passes."""
import numpy as np
from .common import seed,fingerprint
DEPTH=(1,2,4,8,16,32,64)
W=32
STEPS=1600
WIDTH=512
BATCH=5
def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-32,32)))
def normalize(x):
    s=1/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+1.e-4)
    return x*s,s
def dnorm(d,x,s):
    return (d-x*np.mean(d*x,axis=-1,keepdims=True))*s
def matgrad(x,g):
    return x.reshape(-1,x.shape[-1]).T@g.reshape(-1,g.shape[-1])
def activate(x):
    return np.maximum(.10*x,x)
def dact(x):
    return np.where(x>=0,np.float32(1),np.float32(.10))
def init(dim,rng):
    def weight(k,n): return rng.normal(0,1/np.sqrt(k),(k,n)).astype('f')
    weights={'a':weight(dim,W),'b':np.zeros(W,'f'),'h':weight(W,3),'k':np.array([-1.2,-2.,1.5],'f')}
    for i in range(len(DEPTH)):
        weights['w'+str(i)]=weight(W,W*3)*.65
        weights['b'+str(i)]=np.zeros(W,'f')
    return weights
def forward(x,m,rng=None):
    train=rng is not None
    h,s=normalize(x@m['a']+m['b'])
    cache=[(x,h,s)]
    for i,d in enumerate(DEPTH):
        # Channel dropout, constant over the height of one window.
        mask=(rng.random((len(x),1,W))>=.09).astype('f')/.91 if train else 1.
        v=activate(h)*mask
        u=v@m['w'+str(i)]
        t=u[:,:,:W].copy()
        t[:,d:]+=u[:,:-d,W:2*W]
        t[:,:-d]+=u[:,d:,2*W:]
        y,s=normalize(h+t+m['b'+str(i)])
        if train: cache.append((h,v,y,s,mask))
        h=y
    return sigmoid(h@m['h']+m['k']),cache
def backward(delta,cache,m):
    grads={}
    h=cache[-1][2]
    grads['h']=matgrad(h,delta)
    grads['k']=delta.sum(axis=(0,1))
    dh=delta@m['h'].T
    for i in reversed(range(len(DEPTH))):
        x,v,y,s,mask=cache[i+1]
        d=DEPTH[i]
        dh=dnorm(dh,y,s)
        dt=np.zeros((*x.shape[:2],W*3),'f')
        dt[:,:,:W]=dh
        dt[:,:-d,W:2*W]=dh[:,d:]
        dt[:,d:,2*W:]=dh[:,:-d]
        grads['b'+str(i)]=dh.sum(axis=(0,1))
        grads['w'+str(i)]=matgrad(v,dt)
        dh=dh+(dt@m['w'+str(i)].T)*dact(x)*mask
    x,h,s=cache[0]
    dv=dnorm(dh,h,s)
    grads['a']=matgrad(x,dv)
    grads['b']=dv.sum(axis=(0,1))
    return grads
def step(m,grads,mt,vt,j,total):
    a=.002*(.09+.91*.5*(1+np.cos(np.pi*j/total)))*min(1,j/55)
    for key,g in grads.items():
        mt[key]*=.90
        mt[key]+=.10*g
        vt[key]*=.99
        vt[key]+=.01*g*g
        m[key]-=a*((mt[key]/(1-.90**j))/(np.sqrt(vt[key]/(1-.99**j))+1.e-7)+.00025*m[key])
def baseline(x,y):
    a=np.c_[x,np.ones(len(x))].astype('d')
    w=np.zeros(a.shape[1])
    w[-1]=-1.0
    reg=np.eye(len(w))*max(.1,len(a)*1.e-4)
    reg[-1,-1]=1.e-5
    for _ in range(22):
        p=sigmoid(a@w)
        g=a.T@(p-y[:,0])+reg@w
        h=a.T@(a*(p*(1.-p))[:,None])+reg
        dw=np.linalg.solve(h,g)
        w-=dw
        if abs(dw).max()<1.e-7: break
    return {'coef':w.astype('f')}
def transform(x,mu,sd):
    return np.ascontiguousarray(np.clip((x[:,:len(mu)]-mu)/sd,-6,6),dtype='f')
def fit(train,X,Y,method,dim,steps=STEPS,progress=None):
    train=sorted(train)
    lengths=np.array([len(X[t]) for t in train])
    ends=np.cumsum(lengths)
    starts=ends-lengths
    x=np.concatenate([X[t][:,:dim] for t in train])
    mu=x.mean(0,dtype='d').astype('f')
    sd=np.maximum(x.std(0,dtype='d'),1.e-5).astype('f')
    x=transform(x,mu,sd)
    y=np.concatenate([Y[t] for t in train])
    key=seed(method+'/'+fingerprint(train))
    if method=='C':
        m=baseline(x,y)
    else:
        rng=np.random.default_rng(key)
        m=init(dim,rng)
        mt={k:np.zeros_like(v) for k,v in m.items()}
        vt={k:np.zeros_like(v) for k,v in m.items()}
        offsets=np.arange(WIDTH)-WIDTH//2
        weight=np.array([1.,.50,.24],dtype='f')
        for j in range(1,steps+1):
            center=rng.integers(len(x),size=(BATCH,1))
            ix=np.searchsorted(ends,center,side='right')
            ind=center+offsets
            valid=(ind>=starts[ix])&(ind<ends[ix])
            inp=x[np.where(valid,ind,0)]*valid[:,:,None]
            gold=y[np.where(valid,ind,0)]
            p,cache=forward(inp,m,rng)
            # Smoothly downweight artificial cut edges. Padding is outside all trees.
            win=np.minimum(1,(WIDTH//2-np.abs(offsets))/92).astype('f')
            wt=valid*win
            g=(p-gold)*weight*wt[:,:,None]/max(1.,float(wt.sum()))
            grads=backward(g,cache,m)
            step(m,grads,mt,vt,j,steps)
            if progress is not None and (j==20 or j%400==0): progress(j)
    assert all(np.isfinite(v).all() for v in m.values())
    m.update(mu=mu,sd=sd,random_seed=np.array(key,dtype=np.int64))
    return m
def predict(m,x):
    x=transform(x,m['mu'],m['sd'])
    if 'coef' in m:
        w=m['coef']
        p=sigmoid(x@w[:-1]+w[-1])[:,None]
    else:
        p=forward(x[None,:,:],m)[0][0]
    assert np.isfinite(p).all() and np.min(p)>=0 and np.max(p)<=1
    return p
