"""Shared grid alignment. Input z is in m, legacy outputs at bin centres."""
import numpy as np

def combine(p,z,a,offset_cm=0):
    assert z.ndim==a.ndim==p.ndim==1 and np.array_equal(z,np.arange(len(a))*.01)
    assert len(z)>2 and len(p)>2 and min(z[-1],len(p)*.01)>0.
    assert all(np.isfinite(x).all() and 0<=x.min()<=x.max()<=1 for x in (p,a))
    q=(np.arange(len(p))+.5+offset_cm)*.01
    y=np.interp(q,z,a)
    return np.where((q>=z[0])&(q<=z[-1]),.5*p+.5*y,p)
