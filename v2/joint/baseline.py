"""直接运行固定几何基线，所有树独立推理。"""
import argparse
import json
import time
import resource
import shutil
import numpy as np
from pathlib import Path
from dataset import Data
from geometry import profile, peaks
from metrics import source, whorls, stems, SOURCES
from submission import package


def comb(ref):
    # 按来源独立拟合，仅在其他训练树上选择相位、起点和间距。
    out = {}
    for s in SOURCES:
        ids = sorted(k for k in ref if source(k)==s)
        grid = [(start+phase,step) for start in [.6,1.,1.4,2.,3.,4.,5.,6.,7.,8.,9.,10.]
                for step in [.10,.11,.12,.14,.16,.18,.20,.25,.30,.35,.40,.45,.50]
                for phase in [0,.025,.05,.075]]
        values = [np.arange(a,50,b).round(5).tolist() for a,b in grid]
        from metrics import f1
        scores = np.array([[f1(ref[k],g) for g in values] for k in ids])
        for i in range(5):
            keep = np.arange(len(ids))%5!=i
            j = np.argmax(scores[keep].mean(axis=0))
            print('estimated comb',s,i,grid[j],flush=True)
            for k in ids[i::5]:
                out[k] = values[j]
    return out


