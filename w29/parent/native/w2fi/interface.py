"""W2 单树预测。仅输入单棵无标注 LAZ、同网格 L、P、Whorl1 的原概率和冻结参数。"""
from pathlib import Path
import hashlib,json
import numpy as np
from . import expected

def combine(L,P,W,T):
    a,b,c,d=[np.asarray(x,dtype=np.float64) for x in (L,P,W,T)]
    if not (a.ndim==1 and a.shape==b.shape==c.shape==d.shape and len(a)>2):
        raise ValueError('必须提供四条同长的一维厘米曲线')
    for x in (a,b,c,d):
        if not np.isfinite(x).all() or not ((x>=0)&(x<=1)).all():
            raise ValueError('概率须为 0 与 1 之间的有限值')
    return (a+b+c+d)*.25

def member_mean(values):
    if len(values)!=3:raise ValueError('需要三个预先指定的末步模型')
    return np.mean(values,axis=0,dtype=np.float64)

def read_model(spec,n_features,root):
    from .model import restore
    p=Path(root)/spec['file']
    with p.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=spec['sha256']:raise ValueError(p)
    return restore(p,n_features)
def load_config(cfg,root='.'):
    from .model import deterministic
    deterministic()
    return [read_model(s,len(cfg['schema']),root) for s in cfg['models']]

def predict(raw_laz,L,P,W,cfg,*,root='.',models=None):
    from .common import xyz
    from .representation import matrix
    from .model import prob
    X,names,_=matrix(xyz(raw_laz))
    if names!=cfg['schema']:raise ValueError('特征顺序不符')
    nets=models if models is not None else [read_model(s,len(names),root) for s in cfg['models']]
    q=member_mean([prob(m,X) for m in nets])
    p=combine(L,P,W,q)
    z=np.arange(len(p))/100.
    return dict(z=z,T=q,p=p,points_m=np.asarray(expected.decode(z,p,cfg['calibration'])))
