"""In-memory candidate interface. The caller supplies fresh, role-matched parent predictions.
No label, tree identifier or filesystem dependency is used for prediction.
"""
import numpy as np
STEM_SEED = 5611

def blend(grid_a, a, grid_b, b, H, source):
    if source not in ('FI','SE','NO'):
        raise ValueError('unknown source')
    ref = np.r_[.6,1.3,np.arange(2,int(np.ceil(H))+3,dtype=np.float64)]
    if not np.array_equal(grid_a,ref) or not np.array_equal(grid_b,ref):
        raise ValueError('unaligned heights')
    for side,v in enumerate((a,b)):
        u=np.asarray(v)
        if (u.dtype!=np.float64 or u.shape!=ref.shape or not np.isfinite(u).all()
            or np.any(u<0) or ((side==1 or source!='SE') and np.any(u[ref>=H]!=0.))):
            raise ValueError('diameter precision, range or censoring')
    # W29 can have a nonzero Swedish forecast above the scan maximum.
    # Preserve the same blend there. Only the independent branch is censored.
    return np.array([round(.9*float(u)+.1*float(v),7) for u,v in zip(a,b,strict=True)],np.float64)

def predict_tree(source,xyz,parent_z,parent_d,old_peaks,params,*,stem_module):
    if source not in ('NO','FI','SE') or xyz.dtype!=np.float64 or xyz.ndim!=2 or xyz.shape[1]!=3 or not np.isfinite(xyz).all():
        raise ValueError('expected original decoded coordinates in metres')
    stem_fit=params
    H=float(xyz[:,2].max())
    z=np.r_[.6,1.3,np.arange(2,int(np.ceil(H))+3,dtype=np.float64)]
    x=np.asarray(stem_module.extract(xyz,source,z),dtype=np.float32)
    independent=np.asarray(stem_module.predict(stem_fit,x),dtype=np.float64)
    d=blend(parent_z,parent_d,z,independent,H,source)
    return d,old_peaks
