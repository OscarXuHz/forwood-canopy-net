import numpy as np
from . import no_axis as N
from scipy.special import i0e
from scipy.optimize import minimize
LO,HI=-.09,.10
def nll(th,r,R):
    d,ls,lb=th; s=np.exp(ls); rho=np.maximum(R+d,.01); f=1/(1+np.exp(-lb)); lo=np.maximum(R+LO,.0); hi=R+HI
    ring=lambda x,rh:x/s**2*np.exp(-(x-rh)**2/(2*s**2))*i0e(x*rh/s**2)
    # 归一：窗口内积分，用 24 点求积
    x,w=GL; X=lo[:,None]+(hi-lo)[:,None]*x; Zr=(ring(X,rho[:,None])*w).sum(1)*(hi-lo); bg=2*r/(hi**2-lo**2)
    p=(1-f)*ring(r,rho)/np.maximum(Zr,1e-9)+f*bg; return -np.log(np.maximum(p,1e-12)).sum()+.5*((ls-np.log(.03))/.5)**2+.5*(d/.03)**2
g=np.polynomial.legendre.leggauss(24); GL=((g[0]+1)/2,g[1]/2)
def ring_fit(r,R,cap=1500):
    k=(r>R+LO)&(r<R+HI)&(r>0); r,R=r[k],R[k]
    if len(r)<60: return 0.,.03,.5,len(r),0.
    n=len(r)
    if n>cap: i=np.linspace(0,n-1,cap).astype(int); r,R=r[i],R[i]
    o=minimize(nll,(0,np.log(.03),-.5),args=(r,R),method='Nelder-Mead',options=dict(xatol=2e-4,fatol=.02,maxiter=160,initial_simplex=[(0,-3.5,-.5),(.012,-3.5,-.5),(0,-3.1,-.5),(0,-3.5,.6)]))
    h=.004; c=(nll((o.x[0]+h,*o.x[1:]),r,R)+nll((o.x[0]-h,*o.x[1:]),r,R)-2*o.fun)/h**2
    return float(np.clip(o.x[0],-.05,.05)),float(np.exp(o.x[1])),float(1/(1+np.exp(-o.x[2]))),n,float(1/np.sqrt(max(c,1)*n/len(r)))
def measure(a,pz,pd_,iters=3,mask=None):
    A=N.axis(a,pz,pd_)
    if A is None: return None
    lv,ax,ns,Rz,top=A; p=a[(a[:,2]>lv[0])&(a[:,2]<.72*top)]; d=np.zeros(2); H1,H2=.18*top,.53*top
    dz=lambda z:np.interp(z,[H1,H2],d)
    for k in range(iters):
        r=np.hypot(p[:,0]-np.interp(p[:,2],lv,ax[:,0]),p[:,1]-np.interp(p[:,2],lv,ax[:,1])); q=p[r<Rz(p[:,2])+.14]
        kk=lv<=.72*top+.5; ax[kk]=N.refine(q,lv[kk],ax[kk],lambda z:Rz(z)+dz(z),1,0,.07)
        r=np.hypot(p[:,0]-np.interp(p[:,2],lv,ax[:,0]),p[:,1]-np.interp(p[:,2],lv,ax[:,1])); R=Rz(p[:,2]); out=[]
        for lo,hi in ((0,.35),(.35,.72)):
            m=(p[:,2]>=lo*top)&(p[:,2]<hi*top); m=m if mask is None else m&mask(p[:,2]); out.append(ring_fit(r[m],R[m]))
        d=np.array([o[0] for o in out])
    return dict(d1=d[0],d2=d[1],s1=out[0][1],s2=out[1][1],f1=out[0][2],f2=out[1][2],n1=out[0][3],n2=out[1][3],e1=out[0][4],e2=out[1][4],ns=ns,top=top,R1=float(Rz(H1)),R2=float(Rz(H2)))
