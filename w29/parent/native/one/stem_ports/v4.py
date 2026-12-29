"""Read and apply signed S1 fold parameters. No fitting."""
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from . import _v4math as legacy
from ._common import checked,curve,seven,source
from ._metrics import interpolate
from .s1 import recipe

def evaluate(state,src,x):
    source(src)
    def get(k):return state[src+'_'+k]
    t=(x-get('mu'))/get('sd')
    if src=='SE':phi=t.clip(-5,5)
    else:
        a=t.clip(-4,4)
        v=cdist(a,get('centers'),'sqeuclidean')/a.shape[1]
        phi=np.column_stack([a,np.exp(-v)*3,np.exp(-v*.2)*6])-get('mean')
    return get('intercept')+phi@get('w')

def load(path,outer,sha256):
    with np.load(checked(path,sha256),allow_pickle=False) as data:state=dict(data)
    if int(state['outer'])!=outer or str(state['train_sha256'])!=recipe(outer)['train_sha256']:
        raise ValueError('Wrong v4 fold or training identity')
    return state

def predict(state,src,design,*,no_features=None,R=None,T=None,centered=None,rescue=None):
    """P provides joint.design(R,T,src,'regular'), and NO (q,b,A) or FI/SE rescue.apply.
    centered means XYZ with the tree XY mean removed, only for the rescue step.
    """
    src=source(src)
    o=int(state['outer'])
    rec=recipe(o)
    if str(state['train_sha256'])!=rec['train_sha256']:raise ValueError('Wrong v4 identity')
    fn=lambda x:evaluate(state,src,x)
    y=legacy.apply_model(fn,design) if src=='SE' else legacy.smooth(fn,design,.55 if src=='FI' else 1.7)
    if src=='NO':
        if no_features is None:raise ValueError('NO features required')
        _,r=next(legacy.apply_residuals([0],{0:no_features},state['NO_reg'],True))
        backup=list(zip(legacy.GRID,r,strict=True))
        w=rec['v4_no_w']
        y=[(z,(1-w)*d+w*interpolate(backup,z)) for z,d in y]
    else:
        if R is None or T is None or centered is None or not callable(rescue):
            raise ValueError('FI/SE requires P rescue.apply, R, T and centered XYZ')
        y,_=rescue(centered,R,T,y,rec['v4_prior'],src)
    out=curve(y,True).copy()
    out[:,1]=seven(out[:,1])
    return out
