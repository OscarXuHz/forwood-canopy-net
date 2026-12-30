"""Two supervised corrections to the same unlabelled physical profile."""
import numpy as np
from .refine import pava
from .. import _metrics as metrics
from .features import GRID
SEEDS=(122828,122829,122830,122831)
STEPS=136
NAMES=('physical','ridge','net','mean')




def silu(x):return x/(1.+np.exp(-np.clip(x,-60,60)))
def predict(g,model,k):
    def context(x,s):
        ix=np.arange(len(x))
        return (x[np.maximum(0,ix-s)]+x[np.minimum(len(x)-1,ix+s)])*.5
    def neural(i):
        w,b,v,h,t,u=[model[f'n{i}_{j}'] for j in range(6)]
        a=silu(g['x']@w.T+b)
        r=np.c_[a,context(a,1),context(a,3)]
        return (silu(r@v.T+h)@t.T+u)[:,0]*g['gate']*15.
    limit=(65 if metrics.source(k)=='NO' else 26)+np.clip(2*g['U'],0,42)
    def corrected(y):
        r=g['physical']+np.clip(y,-limit,limit)
        return pava(np.clip(r,0,850),1/(8+g['U'])**2)
    ridge=corrected(g['B']@model['beta'])
    net=corrected(np.mean([neural(i) for i in range(len(SEEDS))],0))
    return np.stack([g['physical'],ridge,net,(ridge+net)*.5])


def profile(y):
    assert np.isfinite(y).all() and np.all(y>=0) and len(y)==len(GRID)
    # An explicit interpolation domain on each side of the official grid.
    return [(0.,float(y[0]/1000))]+list(zip(GRID.tolist(),(y/1000).tolist()))
