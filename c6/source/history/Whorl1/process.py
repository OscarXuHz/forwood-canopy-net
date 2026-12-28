"""Ordered point-process posterior, interval decision and training-fold rules."""
import ctypes as c
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from inputs.metrics import SOURCES,source,f1
lib=c.CDLL(str(Path(__file__).resolve().with_name('renewal.so')))
D=160
ptr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
lib.infer.argtypes=[c.c_int,ptr,ptr,ptr,ptr,ptr,c.c_int]
lib.infer.restype=c.c_double
lib.comb.argtypes=[c.c_int,ptr,ptr];lib.comb.restype=None
def posterior(u,K,full=True):
 u=np.ascontiguousarray(u,dtype=np.float64)
 m=np.empty_like(u);p=np.empty_like(u);tail=np.empty_like(u)
 assert K.shape==(4,D) and u.ndim==1 and len(u)
 logZ=lib.infer(len(u),u,K,m,p,tail,int(full))
 assert logZ>=0 and np.isfinite(logZ) and m.max()<=1+1e-7 and m.min()>=0
 if not full:return logZ,m
 assert p.min()>-1e-7 and p.max()<=1+1e-7 and tail.max()<=1+1e-7
 assert np.all(p<=tail+1e-7) and np.all(p+1e-7>=m)
 return logZ,m.clip(0,1),p.clip(0,1),tail.clip(0,1)
def interval(p,tail,en):
 n=len(p);ok=(p>=.02)&(tail>=.01)
 ratio=0.
 for _ in range(15):
  w=np.where(ok,2*p-ratio*tail,-np.inf)
  V=[0.]*(n+11)
  take=bytearray(n)
  for j,gain in enumerate(w.tolist()):
   v=gain+V[j]
   if v>V[j+10]:V[j+11]=v;take[j]=1
   else:V[j+11]=V[j+10]
  ids=[];j=n-1
  while j>=0:
   if take[j]:ids.append(j);j-=11
   else:j-=1
  if not ids:return [int(p.argmax())]
  update=2*p[ids].sum()/(en+tail[ids].sum())
  if abs(update-ratio)<1.e-12:break
  ratio=update
 return ids[::-1]
def cm(z):
 return np.floor(np.asarray(z)*100+.5).astype(int)
def window_truth(z,n):
 # Exact original heights at tolerance boundary, as in metrics.py.
 zz=np.array(z)
 lo=np.ceil(100*(zz-.05-1e-9)).astype(int).clip(0,n)
 hi=(np.floor(100*(zz+.05+1e-9)).astype(int)+1).clip(0,n)
 delta=np.bincount(lo,minlength=n+1)-np.bincount(hi,minlength=n+1)
 return (np.cumsum(delta[:-1])>0).astype('f')
def targets(z,n):
 pos=cm(z).clip(0,n-1)
 delta=np.bincount(pos,minlength=n).astype('d')
 soft=gaussian_filter1d(delta,1.5,mode='reflect')
 assert abs(soft.sum()-len(z))<1e-7
 return np.stack([soft,window_truth(z,n)],axis=0).astype('f')
def kernel(labels,lengths):
 # Hierarchical smoothing. Distances use a 4 m support in 1 cm bins.
 hist=np.zeros((3,4,400))
 for k,zz in labels.items():
  t=cm(zz)
  h=(t[1:]*4//max(1,lengths[k]-1)).clip(0,3)
  d=np.diff(t).clip(1,400)
  np.add.at(hist[SOURCES.index(source(k))],(h,d-1),1.)
 def norm(a):return a/a.sum()
 def geom(mu):
  a=1./np.clip(mu,15.,95.)
  return norm(a*(1-a)**np.arange(400))
 dist=np.arange(1,401.)
 glob=norm(hist.sum((0,1))+100*geom(38.))
 result={}
 for s,sub in zip(SOURCES,hist):
  src=norm(sub.sum(0)+160*glob)
  rows=[]
  for h,row in enumerate(sub):
   phase=norm(hist[:,h].sum(0)+140*glob)
   q=norm(row+65*src+35*phase)
   q=gaussian_filter1d(q,2.75)
   dual=np.convolve(np.r_[0.,q],np.r_[0.,q])[1:401]
   mixed=norm(.88*q+.12*dual)
   g=geom(np.dot(mixed,dist))
   logk=.8*np.clip(np.log(mixed/g),-6.,1.8)
   logk=np.minimum(logk,np.where(dist<=5,-4.8,np.where(dist<=10,-2.,20.)))
   taper=np.clip((dist-120.)/40.,0,1)
   rows.append(np.exp(logk*(.5+.5*np.cos(np.pi*taper)))[:D])
  result[s]=np.ascontiguousarray(rows,dtype='d')
 return result
def grid_values(z):
 a=np.empty(73*241,dtype='d')
 lib.comb(len(z),np.ascontiguousarray(z,dtype='d'),a)
 return a
def grid_spec(i):
 return dict(step_cm=int(i//241+8),start_cm=int(i%241*5))
def teeth(spec):
 return [z/100 for z in range(spec['start_cm'],10001,spec['step_cm'])]
def fit_comb(labels):
 specs={}
 for s in SOURCES:
  ids=sorted(k for k in labels if source(k)==s)
  values=np.stack([grid_values(labels[k]) for k in ids])
  ix=int(np.argmax(values.mean(0)))
  specs[s]=grid_spec(ix)
  g=teeth(specs[s])
  for k,v in zip(ids,values):assert abs(f1(labels[k],g)-v[ix])<1e-12
 return specs
