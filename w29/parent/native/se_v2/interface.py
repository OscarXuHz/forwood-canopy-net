"""V2 无标签单树入口。输入固定 X 的厘米概率、真实扫描和已排除对应组的参数。"""
import json
from pathlib import Path
import numpy as np
from scipy.special import expit
from .directions import NAMES
from . import expected

def correct(p,F,cfg):
    assert cfg['names']==NAMES and F.shape==(len(p),len(NAMES))
    z=np.arange(len(p))/100
    V,offset=expected.features(z,p,'A')
    lp=offset+V@np.asarray(cfg['K']['beta'])
    A=(V-np.asarray(cfg['xmean']))/np.asarray(cfg['xstd'])
    B=(F-np.asarray(cfg['mean']))/np.asarray(cfg['scale'])
    R=np.clip((B-A@np.asarray(cfg['projection']))/np.asarray(cfg['rscale']),-4.,4.)
    adjustment=np.clip(R@np.asarray(cfg['beta']),-.8,.8)
    assert np.isfinite(adjustment).all()
    return expit(lp+adjustment),expit(lp),adjustment

def decode(q,K):
    # 此处 q 已标定，逐句沿用原 K 的标定后路径。
    assert K['source']=='SE' and 0<=q.min()<=q.max()<=1.
    z=np.arange(len(q))/100
    b,rate=expected.intensity(z,q)
    law=list(expected.scenarios(b,rate,K['corr'],K['tops'],z))
    chosen,note=expected.maximize(z,law,False)
    return np.round(z[chosen],6).tolist()

def apply(p,F,cfg):
    q,base,adj=correct(p,F,cfg)
    return dict(z0_cm=0,p=q,points_m=decode(q,cfg['K']))

def predict(raw_laz,p_X,config):
    from .scan import xyz
    from .directions import from_xyz
    F,_=from_xyz(xyz(raw_laz))
    return apply(np.asarray(p_X,dtype=float),F,config)

def main():
    import argparse
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('laz','prior','config','output'):ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args()
    with np.load(a.prior,allow_pickle=False) as z:
        p=z['p']
        assert np.array_equal(z['z'],np.arange(len(p))/100)
    d=predict(a.laz.read_bytes(),p,json.loads(a.config.read_text()))
    with open(a.output,'xb') as f:np.savez_compressed(f,**d)
if __name__=='__main__':main()
