"""Split integrity, training provenance and decoding, in metres."""
import hashlib, json, os
from pathlib import Path
import numpy as np
from .. import metrics
SEED=12271227
def fingerprint(ids):
    return hashlib.sha256(json.dumps(sorted(ids),ensure_ascii=True,separators=(',',':')).encode('ascii')).hexdigest()
def seed(name):
    return int.from_bytes(hashlib.sha256(f'{SEED}/{name}'.encode()).digest()[:4],'big')
def grid(z):
    return np.arange(int(np.ceil(100*float(np.max(z))))+1,dtype=np.float64)/100
