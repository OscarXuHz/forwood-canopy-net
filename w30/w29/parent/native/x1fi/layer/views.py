"""Point-level variants. No labels used in this module."""

import numpy as np, zipfile, io
from .geometry import xyz, transform
views={'O':(0.,1.,1.,0)}
for mode in 'RTH':
    for i,sign in enumerate((1,-1),1):
        views[mode+str(i)]=(sign*7.5,1. if mode=='R' else (.84 if i==1 else .71),
                            1.-sign*.025 if mode=='H' else 1.,72130+i)
def variants(m):
    base='H' if m=='N' else m
    return ['O']+([base+'1',base+'2'] if base in ('R','T','H') else [])
def alter(p,v):
    if v=='O':return p
    angle,keep,scale,seed=views[v]
    a=np.deg2rad(angle)
    q=p[np.random.default_rng(seed).random(len(p))<keep] if keep<1. else p.copy()
    q[:,:2]=q[:,:2]@np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
    q[:,2]*=scale
    return q
def restore(z,zv,prob,v):
    if v=='O':
        assert np.array_equal(z,zv)
        return prob
    return np.interp(z*views[v][2],zv,prob,left=0.,right=0.)
