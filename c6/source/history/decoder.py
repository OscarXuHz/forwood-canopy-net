"""Predeclared finite suppression grid and K option. No fitting or labels."""
import numpy as np
from itertools import product
from scipy.ndimage import gaussian_filter1d
import expected
grid=[dict(method='nms',threshold=t,gap_cm=d,sigma_cm=s) for t,d,s in product((.15,.25,.35,.45,.55),(8,11,15,20),(0.,1.5))]
grid.append(dict(method='K'))
def suppress(p,c):
    a=gaussian_filter1d(p,c['sigma_cm'],mode='reflect') if c['sigma_cm'] else p
    allowed=np.flatnonzero(a>=c['threshold'])
    if not len(allowed):return [int(np.argmax(a))/100]
    w=c['gap_cm']
    z=[]
    mask=bytearray(len(a))
    for j in allowed[np.argsort(-a[allowed],kind='stable')].tolist():
        if mask[j]:continue
        z.append(j/100)
        lo=max(0,j-w+1);hi=min(len(mask),j+w)
        mask[lo:hi]=b'\1'*(hi-lo)
    return sorted(z)
def decode(p,rule):
    c=rule['option']
    if c['method']=='nms':return suppress(p,c)
    assert c['method']=='K'
    return expected.decode(np.arange(len(p))/100,p,rule['model'])
