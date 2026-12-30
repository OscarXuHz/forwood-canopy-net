"""C v2 deployment with the original fitted coefficients. No selection or file caches."""
import io,json
from pathlib import Path
import laspy
import numpy as np
from . import track,no_ring,signal

ROOT=Path(__file__).resolve().parent
FI_SE={x['source']:x for x in json.loads((ROOT/'final_fit.json').read_bytes())}
NO=json.loads((ROOT/'no_final_fit.json').read_bytes())
assert (FI_SE['FI']['lam'], FI_SE['SE']['lam'], NO['mode'], NO['lam'])==(.3,.1,'比例',3)

def predict(source,z,D,raw,kernel):
    cloud=laspy.read(io.BytesIO(raw),laz_backend=laspy.LazBackend.Lazrs)
    a=np.stack([cloud.x,cloud.y,cloud.z],1).astype(float)
    a=a[np.argsort(a[:,2],kind='stable')]
    if source=='NO':
        m=no_ring.measure(a,z,D)
        x,C1,H,s,f,ns,n=([2000*m['d1'],2000*m['R1'],m['top'],m['s1']*1000,
                          m['f1'],m['ns'],m['n1']] if m else [0,0,0,0,1,0,0])
        features=(np.asarray([x,C1,H,s],dtype=float)-NO['mean'])/NO['sd']
        pp=(np.r_[features,1.]@np.asarray(NO['coef']))*(ns>=10 and f<=.7)
        assert C1>0
        d=D*1000
        result=(d+np.clip(pp*(d/C1),-.08*d,.08*d))/1000
    else:
        r=track.track(a,z,D) or dict(zz=np.zeros(0))
        X=signal.feats(source=='FI',z,D,r,kernel)
        b=np.asarray(FI_SE[source]['coef'])
        result=np.where(D>0,D+X@b/1000,D)
    # Preserve C's seven-place CSV boundary before the six-member reduction.
    return np.asarray([float('%.7f'%d) for d in result])
