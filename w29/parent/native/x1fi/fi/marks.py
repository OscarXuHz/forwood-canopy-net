"""Rotation-pooled local stem and branch marks, independent for each tree."""
import math, io
import numpy as np
from scipy.ndimage import gaussian_filter1d as smooth, uniform_filter1d as box, uniform_filter, maximum_filter1d
from .inputs.metrics import source,SOURCES
def from_laz(b,k):
 import laspy
 with laspy.open(io.BytesIO(b),laz_backend=laspy.LazBackend.Lazrs) as f:
  a=f.read()
 xyz=a.xyz
 del a
 return extract(xyz,k)
def bootstrap(x,y,z):
 m=(z>=.55)&(z<1.75)
 if m.sum()<40:m=(z<3.)
 if m.sum()<12:m=np.ones(len(x),bool)
 a=x[m];b=y[m]
 # Densest half-metre neighborhood at breast height, then consensus circles.
 stride=max(1,len(a)//15000)
 a=a[::stride];b=b[::stride]
 x0,y0=np.median(a),np.median(b)
 ok=(abs(a-x0)<4)&(abs(b-y0)<4)
 if ok.sum()>=20:
  g,_,_=np.histogram2d(a[ok]-x0,b[ok]-y0,160,[[-4,4],[-4,4]])
  i,j=np.unravel_index(uniform_filter(g,11).argmax(),g.shape)
  x0+=.05*(i-79.5);y0+=.05*(j-79.5)
 ok=(a-x0)**2+(b-y0)**2<.48**2
 if ok.sum()>=15:a,b=a[ok],b[ok]
 rng=np.random.default_rng(122701)
 if len(a)>1800:
  ii=rng.choice(len(a),1800,replace=False)
  a,b=a[ii],b[ii]
 x0,y0=np.median(a),np.median(b)
 fallback=np.array([x0,y0,np.clip(np.median(np.hypot(a-x0,b-y0)),.035,.24)])
 I,J,L=rng.integers(0,len(a),size=(3,480))
 u,v=a[J]-a[I],b[J]-b[I];w,h=a[L]-a[I],b[L]-b[I]
 e=.5*(u*u+v*v);f=.5*(w*w+h*h)
 den=u*h-v*w
 den[np.abs(den)<.0002]=np.nan
 dx,dy=(e*h-f*v)/den,(f*u-e*w)/den
 r=np.hypot(dx,dy);xx=a[I]+dx;yy=b[I]+dy
 ok=(r>=.022)&(r<.36)&((xx-x0)**2+(yy-y0)**2<.38**2)
 if ok.sum()==0:return fallback
 xx,yy,r=xx[ok],yy[ok],r[ok]
 d=np.sqrt((xx[:,None]-a)**2+(yy[:,None]-b)**2)-r[:,None]
 score=(1/(1+(d/.016)**2)).sum(1)-.2*(d<-.027).sum(1)
 best=score.argmax()
 return np.array((xx[best],yy[best],r[best]))
def fit_axis(x,y,z,H):
 width=.18
 M=max(3,int(math.ceil(H/width)))
 idx=np.clip((z/width).astype(np.int32),0,M-1)
 order=np.argsort(idx,kind='stable')
 ends=np.r_[0,np.cumsum(np.bincount(idx,minlength=M))]
 base=bootstrap(x,y,z)
 start=min(M-1,int(1.13/width))
 fit=np.zeros((M,4))
 for direction,steps in ((1,range(start,M)),(-1,range(start-1,-1,-1))):
  state=base.copy() if direction==1 else fit[start,:3].copy()
  speed=np.zeros(2)
  for j in steps:
   last=state.copy()
   prior=last.copy()
   prior[:2]+=speed
   prior[2]=np.clip(prior[2]*(1-direction*.55*width/max(2.,H-j*width)),.011,.42)
   inds=order[ends[j]:ends[j+1]]
   inds=inds[::max(1,len(inds)//1800)]
   a,b=x[inds],y[inds]
   near=(a-prior[0])**2+(b-prior[1])**2 < (prior[2]+.105)**2
   a,b=a[near],b[near]
   state=prior.copy()
   quality=0.
   if len(a)>=5:
    for scale in (.032,.016,.010,.007):
     xx,yy=a-state[0],b-state[1]
     rho=np.sqrt(xx*xx+yy*yy+1e-12)
     err=rho-state[2]
     weight=1/(1+(err/scale)**2)**1.5
     jac=np.stack([xx/rho,yy/rho,np.ones_like(rho)],axis=1)
     ww=jac.T*weight
     lam=np.array([1.,1.,2.])*max(.5,len(a)*.012)
     step=np.linalg.solve(ww@jac+np.diag(lam),ww@err+lam*(prior-state))
     state+=np.clip(step,-.025,.025)
     state[2]=np.clip(state[2],max(.009,prior[2]-.012),min(.45,prior[2]+(.025 if j<4 else .009)))
    quality=float(np.mean(np.abs(err)<.014))
    if (abs(err)<.02).sum()<4:state=prior
   speed=.68*speed+.32*np.clip(state[:2]-last[:2],-.033,.033)
   speed*=.96 if quality>.03 else .65
   fit[j,:3]=state;fit[j,3]=quality
 heights=(np.arange(M)+.5)*width
 target=np.arange(int(math.ceil(H*100))+1)/100
 return np.stack([np.interp(target,heights,smooth(v,s,mode='nearest')) for v,s in zip(fit.T,(.85,.85,1.65,1.0))],1)
def extract(xyz,k):
 x,y,z=xyz.T
 assert len(z)>0 and np.isfinite(xyz).all()
 H=float(np.max(z));assert 0<H<=100
 n=int(math.ceil(100*H))+1
 traj=fit_axis(x,y,z,H)
 xc,yc,r,q=traj.T
 assert len(xc)==n
 i=np.clip(np.floor(z*100+.5).astype(np.int32),0,n-1)
 dx=(x-xc[i]).astype('f');dy=(y-yc[i]).astype('f')
 rho=np.sqrt(dx*dx+dy*dy)
 dist=rho-r[i].astype('f')
 S=24
 ang=np.floor(np.arctan2(dy,dx)*(S/(2*np.pi))).astype(np.int32)%S
 del dx,dy
 # Log counts, angular dispersion and fractional shell occupancy.
 out=[]
 def put(*cols):
  for col in cols:out.append(np.broadcast_to(col,(n,)).astype('f'))
 u=np.arange(n)/100.
 put(u,u/H,H,H-u,r,q,np.hypot(np.gradient(xc),np.gradient(yc))*100)
 put(*(float(source(k)==s) for s in SOURCES))
 counts=np.bincount(i,minlength=n).astype(float)
 total=np.log1p(counts)
 put(total,np.log1p(box(counts,61).clip(0)),total-smooth(total,12))
 def profile(zz,aa,nb,bands):
  return np.bincount((bands*S+aa)*n+zz,minlength=nb*S*n).reshape(nb,S,n).astype('f')
 edges=np.array([-.016,.005,.015,.035,.075,.15,.30,.65],dtype='f')
 bins=np.searchsorted(edges,dist).astype(np.int32)
 shell=profile(i,ang,len(edges)+1,bins)
 for A in shell:
  c=A.sum(0)
  g=np.log1p(c)
  occ=(A>0).sum(0)
  put(g,occ,c/(counts+2),A.max(0)/(c+1),g-smooth(g,12),np.log1p(box(c,11).clip(0)))
 for lo,hi in ((0.,.075),(.075,.175),(.175,.4),(.4,1.)):
  m=(rho>=lo)&(rho<hi)
  put(np.log1p(np.bincount(i[m],minlength=n)))
 for lo,hi in ((0,3),(2,5),(3,7),(5,9)):
  a=shell[lo:hi].sum(0)
  a=box(a,5,axis=1,mode='constant').clip(0)
  occ=(a>0)
  c=a.sum(0)
  put(np.log1p(c),occ.sum(0),np.sum(occ & ~np.roll(occ,1,axis=0),axis=0),
      np.sqrt((a*a).sum(0))/(c+1),
      np.log1p(c)-smooth(np.log1p(c),25))
 # Vote for a common attachment height along signed radial slopes.
 m=(dist>=.006)&(dist<.246)
 loc=i[m];dd=dist[m];aa=ang[m]
 layer=np.searchsorted(np.array([.034,.085,.153],dtype='f'),dd).astype(np.int32)
 for slope in (-1.,-.45,0.,.45,1.,1.8):
  zz=np.clip(loc-np.rint(dd*(slope*100)).astype(np.int32),0,n-1)
  p=profile(zz,aa,4,layer)
  w=maximum_filter1d(box(p,5,axis=-1).clip(0),3,axis=1,mode='wrap')
  chain=np.min(np.log1p(w[:3]),axis=0)
  reach=np.min(np.log1p(w[1:]),axis=0)
  put(np.log1p(p.sum((0,1))),chain.sum(0),chain.max(0),reach.sum(0),
      (chain>0).sum(0),np.minimum(w[0],w[1]).sum(0)**.3)
 # Per-sector bark residuals and roughness. Trunk fit never uses reference XY.
 m=(abs(dist)<.04)
 a=(ang[m]*n+i[m])
 c=np.bincount(a,minlength=S*n).reshape(S,n)
 e=np.bincount(a,weights=dist[m],minlength=S*n).reshape(S,n)/(c+.1)
 put(e.max(0),e.min(0),e.mean(0),e.std(0),np.maximum(e,0).sum(0),np.abs(np.gradient(e,axis=1)).sum(0))
 X=np.ascontiguousarray(np.stack(out,axis=1),dtype='f')
 return X,dict(maxZ=H,n=len(x),grid_n=n,source=source(k))
