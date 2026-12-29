"""Original feature arithmetic on explicit data in memory."""
import numpy as np
STEP=.02
u=np.arange(-50,51)*STEP
def kernel(T):
    def delta(t):
        h=T[t][2:]
        return np.angle(np.mean(np.exp(2j*np.pi*h)))/(2*np.pi)
    trees=sorted(T)
    d=np.array([delta(t) for t in trees]); pr=lambda x:np.array([np.exp(-.5*((d-y)/.03)**2).sum() for y in x])*(abs(x)<=.5)
    k=pr(u)*(1-abs(u))+pr(u-1)*(1-abs(u))*(u>0)+pr(u+1)*(1-abs(u))*(u<0); return k/k.sum()
def conv(v,k):
    n=len(k)//2; w=np.isfinite(v).astype(float); V=np.convolve(np.r_[np.zeros(n),np.nan_to_num(v),np.zeros(n)],k[::-1],'valid'); W=np.convolve(np.r_[np.zeros(n),w,np.zeros(n)],k[::-1],'valid'); return V/np.maximum(W,1e-9),W
box=lambda h:np.ones(2*int(round(h/STEP))+1)/(2*int(round(h/STEP))+1)

def feats(is_fi,z,D,r,ker):
    X=np.zeros((len(z),6))
    p=D*1000
    if len(r['zz'])>120:
        zz=r['zz']; S=r['S']; main=ker if is_fi else box(.3); L=[conv(S[:,0],main),conv(S[:,1],main),conv(S[:,0],box(.6))]
        sec=conv(np.nan_to_num(S[:,2])/36,main)[0]; j=np.clip(np.round(z/STEP).astype(int),0,len(zz)-1); inside=z<=zz[-1]
        cov=np.minimum(L[0][1],1)[j]; q=np.where(inside&(cov>.15),cov*np.clip(sec[j]/.6,0,1),0); hi=np.clip(z/z.max()-.55,0,None)*4
        # 先验曲线也按同一个核平均，修正量只留局部差
        P=np.interp(zz,z,p); 
        for a,(v,w) in enumerate(L):
            kk=main if a<2 else box(.6); m=np.where(np.isfinite(S[:,1 if a==1 else 0]),P,np.nan); d=v[j]-conv(m,kk)[0][j]
            d=25*np.tanh(np.nan_to_num(d)/25); X[:,2*a]=q*d; X[:,2*a+1]=q*hi*d
    return X
