import math
from ._blend import predict
from ._metrics import interpolate
def validate(p):
    t=[(float(z),float(d)) for z,d in p]
    if not t or not all(0<=d<2 and math.isfinite(z) for z,d in t):
        raise ValueError('missing or invalid member curve')
    if any(z2<=z1 for (z1,_),(z2,_) in zip(t,t[1:])):
        raise ValueError('heights must be unique and sorted')
    return t

def fold_curve(lock,outer,profiles):
    """One prediction per C3 height. The caller supplies the six *same-fit* profiles."""
    if set(lock['members'])!=set(profiles):raise ValueError('missing or unexpected member')
    s={m:validate(p) for m,p in profiles.items()}
    out=[]
    for z,y in s['C3']:
        values={}
        for m,p in s.items():
            v=interpolate(p,z)
            values[m]=y if v is None else v
        out.append((z,predict(lock,outer,values)))
    return out

def five_fold_mean(lock,by_fold):
    """Predeclared future use only. Five full sets of fold-specific predictions."""
    if set(by_fold)!=set(range(5)):raise ValueError('expected exactly five complete fold sets')
    rows=[fold_curve(lock,o,by_fold[o]) for o in range(5)]
    if not all([z for z,_ in r]==[z for z,_ in rows[0]] for r in rows):
        raise ValueError('different C3 height grids')
    return [(z,math.fsum(r[i][1] for r in rows)/5) for i,(z,_) in enumerate(rows[0])]

