"""Ordered point-process posterior, interval decision and training-fold rules."""
import ctypes as c
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from .inputs.metrics import SOURCES,source,f1
lib=c.CDLL(str((Path(__file__).resolve().parent/'renewal.so')))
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
