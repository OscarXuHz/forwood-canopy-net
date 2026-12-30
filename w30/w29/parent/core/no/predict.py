"""Single anonymous NO LAZ, no labels or fold files required."""
import json, math
from pathlib import Path
import numpy as np
import cnn
import geometry_j,method_j,views
from decision import decide

THIN=(122716,122717,122718)
CONFIG=[('J',1.,16,None),('tight',.75,24,None),('wide',1.30,12,None)]
CONFIG += [('drop'+str(seed),1.,16,seed) for seed in THIN]
RAW_NAMES=[a[0] for a in CONFIG]+['net'+str(s) for s in cnn.SEEDS]

def extract(raw):
    g=geometry_j.cloud(raw)
    profiles={'J':geometry_j.features(g)}
    for name,scale,sectors,seed in CONFIG[1:]:
        h=views.cloud(raw,scale,sectors,seed)
        assert h['H']==g['H'] and np.array_equal(h['z'],g['z'])
        profiles[name]=views.features(h,scale)
    return g,profiles,cnn.channels(raw,g)

def combine(H,parts):
    n=len(parts['J'])
    z=np.arange(math.ceil(H*100)+1)/100
    assert len(z)-n in (0,1) and set(parts)==set(RAW_NAMES)
    x={k:np.pad(v,(0,len(z)-n),mode='edge') for k,v in parts.items()}
    th=np.array([x['drop'+str(s)] for s in THIN])
    nets=np.array([x['net'+str(s)] for s in cnn.SEEDS])
    x['S']=(x['J']+th.sum(0))/4
    x['P']=(x['J']+x['tight']+x['wide'])/3
    x['E']=.75*x['P']+.25*th.mean(0)
    x['N']=nets.mean(0)
    x['B']=.5*(x['E']+x['N'])
    assert all(v.shape==z.shape and np.isfinite(v).all() and np.all((v>=0)&(v<=1)) for v in x.values())
    x.update(z=z,J_n=n,maxZ=H)
    return x

def load_arrays(path):
    with np.load(path,allow_pickle=False) as a:
        return dict(a)

def infer(laz,model_dir):
    g,profiles,x=extract(laz if isinstance(laz,bytes) else Path(laz).read_bytes())
    d=Path(model_dir)
    parts={}
    for name in RAW_NAMES:
        model=load_arrays(d/(name+'.npz'))
        if name in profiles:
            parts[name]=method_j.probability(model,*profiles[name])
        else:
            parts[name]=cnn.predict(cnn.restore(model),x)
    raw=combine(g['H'],parts)
    val,_,_=decide(raw,json.loads((d/'calibration.json').read_text()),False)
    return {**raw,**val}

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('laz')
    ap.add_argument('model_dir')
    ap.add_argument('output_npz')
    a=ap.parse_args()
    out=infer(a.laz,a.model_dir)
    with open(a.output_npz,'xb') as f:
        np.savez_compressed(f,**out)
