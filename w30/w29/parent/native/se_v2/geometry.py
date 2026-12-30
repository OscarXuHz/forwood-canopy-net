"""One tree at a time. No references are accessed by this module."""
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
import ctypes as ct
from scipy import ndimage as ndi
from scipy.linalg import solveh_banded
from scipy.interpolate import CubicSpline
from scipy.special import expit
F64=np.float64
ptr=ct.c_void_p
def lib(name):
    return ct.CDLL(str((ROOT/(name+'.so')).resolve()))
def smooth_axis(o,lam,rad=False):
    # Weighted least squares with a second-difference penalty, robust to false circles.
    n=len(o)
    d=np.array([1,5]+[6]*(n-4)+[5,1],float)*lam
    e=np.array([-2]+[-4]*(n-3)+[-2,0],float)*lam
    f=np.ones(n)*lam
    w=(.00045+np.clip((o[:,3]-.040)*1.9,0,1)**1.65)
    v=o[:,2:3] if rad else o[:,:2]
    w0=w.copy()
    for _ in range(4):
        fit=solveh_banded(np.array([w+d,e,f]),v*w[:,None],lower=True)
        err=np.linalg.norm(v-fit,axis=1)/(.009 if rad else .016)
        w=w0/(1+err**2)
    return fit
def center(p):
    m=int(np.ceil(p[:,2].max()*10))+1
    o=np.empty((m,4),float)
    assert p.flags.c_contiguous and p.dtype==F64 and p.shape[1]==3
    func=lib('spine').spine
    func.restype=None
    guide=None
    for _ in range(2):
        func(len(p),ptr(p.ctypes.data),m,ptr(o.ctypes.data),ptr(guide.ctypes.data) if guide is not None else None)
        guide=np.ascontiguousarray(np.column_stack([smooth_axis(o,9),smooth_axis(o,140,True)]))
        guide[:,2]=guide[:,2].clip(.007,.40)
        u=np.arange(m)
        anchor=guide[m*9//20,2]
        top=np.maximum(.008,1.23*anchor*np.maximum(0,(m-u)/(.55*m))**.72+.005)
        guide[u>m*9//20,2]=np.minimum(guide[:,2],top)[u>m*9//20]
    n=int(np.ceil(p[:,2].max()*100))+1
    z=np.arange(n)
    s=CubicSpline(np.arange(m)*10,guide)(z)
    s[:,2]=s[:,2].clip(.007,.40)
    q=np.interp(z,np.arange(m)*10,o[:,3])
    return np.ascontiguousarray(s),q
