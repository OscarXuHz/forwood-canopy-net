"""Compatibility layer for the original S1 five-fold specification. No fitting.
P must supply each same-fold v4 geometric prediction after its own fallback.
"""
from pathlib import Path
import io,json,math
import numpy as np
from ._common import checked,curve,params,seven
from ._metrics import source,grid
from . import _profiles
PLAN=params('s1_plan.json','c981b0860cfa61f1c91cc0cad32a645ffe8c8dd1270d6eef25871e30ea745817')

def recipe(o):
    if type(o) is not int or o not in range(5):raise ValueError('Expected original outer index 0..4')
    return PLAN['by_outer'][str(o)]

def predict_fold(outer,profiles):
    """One full, same-fold C3 and all contributors with nonzero coefficients."""
    w=recipe(outer)['weights']
    required={m for m,v in zip(PLAN['members'],w,strict=True) if v>0}
    if not required<=set(profiles)<=set(PLAN['members']):
        raise ValueError('Missing weighted member or unexpected profile')
    main=curve(profiles['C3'],True)
    supplied={m:curve(v).tolist() for m,v in profiles.items()}
    if not np.array_equal(main[:,1],seven(main[:,1])):raise ValueError('Expected fold-specific seven-place C3')
    # Replace an absent zero-weight column only. Nonzero columns cannot be skipped.
    all_profiles={m:supplied.get(m,supplied['C3']) for m in PLAN['members']}
    return curve(_profiles.fold_curve(PLAN,outer,all_profiles),True)

def predict(by_fold):
    if set(by_fold)!=set(range(5)):raise ValueError('All five fold suites required')
    ys=[predict_fold(o,by_fold[o]) for o in range(5)]
    if not all(np.array_equal(y[:,0],ys[0][:,0]) for y in ys):raise ValueError('Fold grids differ')
    x=[math.fsum(row)/5 for row in zip(*(y[:,1] for y in ys),strict=True)]
    return curve(np.column_stack([ys[0][:,0],x]),True)

def components(outer,src,v4,B_components):
    """Build same-fold B and C3. The V4 input must already have NO mixing or FI/SE rescue."""
    rec=recipe(outer)
    weights=np.array(rec['B'][src])
    x=np.asarray(B_components)
    if x.shape!=(601,23) or not np.isfinite(x).all() or x.min()<0 or x.max()>=2:
        raise ValueError('Expected the 23 B components in original column order, 0..60 by 0.1 m')
    raw=x@weights
    b=np.array([float(f'{y:.12f}') for y in raw])
    a=curve(v4,True);ix=np.rint(a[:,0]*10).astype(int)
    if ix[-1]>600:raise ValueError('B grid too short for v4')
    y=seven(.8*seven(a[:,1])+.2*b[ix])
    return {'C3':np.column_stack([a[:,0],y]),'B':np.column_stack([np.arange(601)/10,b])}

def paths(outer,asset_root):
    root=Path(asset_root)/'S1'/str(outer)
    return {f:checked(root/f,a['sha256']) for f,a in recipe(outer)['assets'].items()}

def read_states(outer,asset_root):
    files=paths(outer,asset_root)
    from ._radius import model as rad
    from ._b import models as bm
    with np.load(files['B/model.npz'],allow_pickle=False) as data:b=dict(data)
    with np.load(files['Target/model.npz'],allow_pickle=False) as data:t=dict(data)
    state=dict(B=b,B_nets=bm.instantiate(b),Target=t,outer=outer,
               Stem1_S=rad.restore(files['Stem1/122701.pt'].parent))
    if 'Stem2/L.json' in files:
        l=json.loads(files['Stem2/L.json'].read_bytes())
        if l['method']!='L':raise ValueError('Stem2_L requires fixed L')
        state['Stem2_L']=l
    return state

def geometry(tree,laz_bytes):
    """Extract each input once per tree. Library paths are local to the package."""
    import laspy
    from ._b import geometry as bg,design as bd
    from ._target import points,resolve,features
    from ._radius import geometry as rg
    from ._linear import geometry as lg
    if not isinstance(tree,str) or not tree:raise ValueError('Original string ID required')
    if not isinstance(laz_bytes,(bytes,bytearray,memoryview)):raise TypeError('Expected LAZ bytes')
    laz_bytes=bytes(laz_bytes)
    xyz=laspy.read(io.BytesIO(laz_bytes),laz_backend=laspy.LazBackend.Lazrs).xyz
    b=bg.estimate(xyz);b['grid'],b['base']=bg.baseline(b);b['npts']=len(xyz)
    u=bd.maps(b,tree)
    if not np.array_equal(u['grid'],np.arange(601)/10):raise ValueError('Unexpected B height grid')
    g,_=resolve.resolve(points.readcloud(laz_bytes,tree),tree)
    return dict(tree=tree,B=u,Target=features.transform(g,tree),Stem1_S=rg.extract(laz_bytes,tree),
                Stem2_L=lg.extract(lg.load_xyz(laz_bytes),tree)[0])

def fold_inputs(features,state,v4):
    from ._target import model as tm
    from ._radius import model as rm
    from ._linear import model as lm
    from ._b import models as bm
    k=features['tree'];o=state['outer'];s=source(k)
    pred=bm.predict(features['B'],state['B'],state['B_nets'])
    out=components(o,s,v4,pred)
    choice=recipe(o)['target_choice'][s]
    yy=tm.predict(features['Target'],state['Target'],k)[tm.NAMES.index(choice)]
    out['Target']=[(z,float(f'{d:.12f}')) for z,d in tm.profile(yy)]
    r=rm.predict(features['Stem1_S'],state['Stem1_S'])
    out['Stem1_S']=np.column_stack([r['Z'],r['S']])
    if 'Stem2_L' in state:
        v=features['Stem2_L']
        ix=np.rint(np.array(grid(v[-1,0]))*10).astype(int)-6
        out['Stem2_L']=np.column_stack([v[ix,0],lm.predict(k,v,state['Stem2_L'])[ix]])
    return out

def from_v4(tree,laz_bytes,v4_by_outer,states):
    """One tree only. Caller must authenticate all five fold-specific v4 inputs."""
    if set(v4_by_outer)!=set(range(5)) or set(states)!=set(range(5)):
        raise ValueError('Missing fold-specific v4 or frozen state')
    if any(states[o]['outer']!=o for o in range(5)):raise ValueError('Fold and model mismatch')
    x=geometry(tree,laz_bytes)
    return predict({o:fold_inputs(x,states[o],v4_by_outer[o]) for o in range(5)})
