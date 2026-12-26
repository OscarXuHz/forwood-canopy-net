"""整来源留出与同来源分树交叉验证，使用 v2 训练树校准几何预测。"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d

from metrics import SOURCES, source, interpolate, whorls, stems
from baseline import comb, Data, package


def features(result):
    profile,counts,H,q = result
    z,d = np.array(profile).T
    dbh = d[1]
    rel = np.minimum(1,z/H)
    taper = np.maximum(0,1-rel)**.72
    volume = np.log1p(counts.sum()/H)
    one = np.ones_like(z)
    X = np.column_stack([one,d,dbh*one,H*one,rel,taper,dbh*taper,H*taper,q*one,
                         volume*one,d*q,d*volume,rel**2,one/(z+.5),dbh/(z+.5),
                         taper*volume,taper*q,dbh*H*taper,dbh**2*taper])
    t = np.arange(.605,H,.02)
    j = np.rint((t-.005)*100).astype(int)
    channels = [t,t/H,(t/H)**2,np.exp(-t/2),np.exp(-t/6),np.interp(t,z,d),
                np.full_like(t,H),np.full_like(t,q),np.full_like(t,volume)]
    for c in counts:
        a,b,e,g = [gaussian_filter1d(c.astype(float),sigma)[j] for sigma in [1.8,5,18,60]]
        channels.extend([np.log1p(b),np.log1p(g),np.log((a+.05)/(e+.05)),
                         np.log((b+.05)/(e+.05)), (a-b)/(e+.1),
                         (b-e)/(e+.1), (e-g)/(g+.1), np.sqrt((b+.01)/(g+.01))])
    Y = np.column_stack(channels)
    return z,d,X,t,Y


def fit(X,y,penalty):
    keep = np.isfinite(y)
    X,y = X[keep],y[keep]
    median = X.mean(0)
    scale = X.std(0).clip(.00001)
    a = ((X-median)/scale).clip(-5,5)
    w = np.linalg.solve(a.T@a+len(a)*penalty*np.eye(a.shape[1]),a.T@(y-y.mean()))
    return lambda v:y.mean()+((v-median)/scale).clip(-5,5)@w


