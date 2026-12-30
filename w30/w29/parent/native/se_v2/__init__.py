"""可移植的瑞典 V2 无标签预测。仅依赖本包和数值库。"""
import json
from pathlib import Path
import numpy as np
from .interface import predict as _predict, apply as _apply, decode
from .directions import NAMES

def load_parameters(path=None):
    p=Path(__file__).with_name('parameters.json') if path is None else Path(path)
    cfg=json.loads(p.read_bytes())
    if cfg.get('usage')!='SE-V2-deployment' or cfg.get('names')!=NAMES or cfg['K']['n']!=25 or cfg['K']['source']!='SE':
        raise ValueError('expected the full SE V2 calibration')
    return cfg

def _input(p_X):
    p=np.ascontiguousarray(p_X,dtype=np.float64)
    if p.ndim!=1 or p.size<3 or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError('expected an uncalibrated X probability curve')
    return p

def predict(raw_laz,p_X,config=None):
    """单树 LAZ 字节和未标定 X 概率。p 已标定，点位单位为米。"""
    return _predict(raw_laz,_input(p_X),load_parameters() if config is None else config)

def apply(p_X,F,config=None):
    """已有相同的 43 列单树几何时复用，不再次读取点云。"""
    return _apply(_input(p_X),F,load_parameters() if config is None else config)
