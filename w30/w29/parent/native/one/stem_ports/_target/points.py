from pathlib import Path
import ctypes as ct
import io
import numpy as np
import laspy

from .. import _metrics as metrics
lib=ct.CDLL(str(Path(__file__).resolve().parent/'rings.so'))
I,D,V=ct.c_int,ct.c_double,ct.c_void_p
lib.propose.argtypes=[V,I,D,D,D,I,ct.c_uint,V]
lib.propose.restype=I
lib.refine.argtypes=[V,I,D,D,I,D,D,D,D,D,D,V,V]
lib.refine.restype=None

def readcloud(b,k):
    las=laspy.read(io.BytesIO(b),laz_backend=laspy.LazBackend.Lazrs)
    p=np.empty((len(las),4),dtype='f8')
    p[:,:3]=las.xyz
    p[:,3]=1.
    if metrics.source(k)=='NO':
        # Preserve all points. Prefer strong returns without a hard classification.
        p[:,3]=np.clip(.98+(np.asarray(las.intensity,dtype=float)-23000)*.000063,.53,1.36)
        p[:,3]*=np.where(las.return_number==las.number_of_returns,1.07,.91)
    del las
    p=p[np.argsort(p[:,2],kind='stable')]
    assert len(p) and np.isfinite(p).all() and p[-1,2]>2
    return p

def slab(p,z,w):
    i,j=np.searchsorted(p[:,2],[z-w,z+w])
    return p[i:j]

def initial(p,k):
    H=p[-1,2]
    sparse=metrics.source(k)=='NO'
    zz=np.arange(.5,H-.2,.5)
    rings=np.zeros((len(zz),9,16))
    context=np.zeros((len(zz),12))
    last=p[-min(len(p),max(12,int(len(p)*.0001))):,:3]
    top=slab(p,H,.65)
    apex=np.median(top[:,:2],axis=0)
    for i,z in enumerate(zz):
        w=.63 if sparse else .202
        q=slab(p,z,w)
        lib.propose(q.ctypes.data,len(q),z,w,H,sparse,122827+i,rings[i].ctypes.data)
        t=slab(p,z,.25)
        if len(t):
            pts=t[::max(1,len(t)//2800)]
            m=np.median(pts[:,:2],axis=0)
            rad=np.linalg.norm(pts[:,:2]-m,axis=1)
            context[i]=[len(t),*m,*np.mean(pts[:,:2],axis=0),*np.percentile(rad,[10,30,50,75,90,98]),np.mean(pts[:,3])]
    return dict(H=H,z=zz,apex=apex,apex_spread=np.linalg.norm(top[:,:2]-apex,axis=1).mean(),
                tip=np.median(last,axis=0),rings=rings,context=context,N=len(p))
def measure(p,z,w,sparse,a,scale,cxy,cr,ctilt,cslope,balance):
    pts=slab(p,z,w)
    init=np.zeros(16)
    init[:6]=a
    r=np.empty(16)
    lib.refine(pts.ctypes.data,len(pts),z,w,sparse,scale,cxy,cr,ctilt,cslope,balance,init.ctypes.data,r.ctypes.data)
    return r
