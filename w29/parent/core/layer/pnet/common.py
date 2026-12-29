"""Split integrity, training provenance and decoding, in metres."""
import hashlib, json, os
from pathlib import Path
import numpy as np
import metrics
SEED=12271227
def fingerprint(ids):
    return hashlib.sha256(json.dumps(sorted(ids),ensure_ascii=True,separators=(',',':')).encode('ascii')).hexdigest()
def seed(name):
    return int.from_bytes(hashlib.sha256(f'{SEED}/{name}'.encode()).digest()[:4],'big')
def grid(z):
    return np.arange(int(np.ceil(100*float(np.max(z))))+1,dtype=np.float64)/100
def targets(n,ref):
    x=np.arange(n,dtype=np.float64)/100
    h=np.sort(np.asarray(ref,dtype=np.float64))
    assert len(h) and np.isfinite(h).all()
    a=np.searchsorted(h,x)
    d=np.minimum(abs(x-h[np.maximum(a-1,0)]),abs(x-h[np.minimum(a,len(h)-1)]))
    return np.stack((d<=.05+metrics.EPS,np.exp(-.5*(d/.022)**2),x<=h[-1]+.05+metrics.EPS),axis=1).astype(np.float32)
