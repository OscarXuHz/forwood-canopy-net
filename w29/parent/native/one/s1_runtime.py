"""Independent S1 deployment. One tree at a time, no archive or training inputs."""
from pathlib import Path
from types import SimpleNamespace
import io,json
import numpy as np
from stem_ports import s1,v4,joint_geometry as geo
from stem_ports._metrics import source
from stem_ports._common import checked

ROOT=Path(__file__).resolve().parent
def init_cpu():
    """Call once before using PyTorch, unless configured by the parent."""
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)

def load(root=ROOT):
    """The caller must first authenticate the release archive and its MANIFEST.sha256."""
    root=Path(root)
    proof=json.loads((root/'calibration.json').read_bytes())
    if set(proof)!=set('01234'):raise ValueError('Five calibration records required')
    states={}
    for o in range(5):
        rec=proof[str(o)]
        if rec['train_sha256']!=s1.recipe(o)['train_sha256']:raise ValueError('Training identity mismatch')
        a=s1.read_states(o,root)
        a['v4']=v4.load(root/'S1'/str(o)/'v4.npz',o,rec['sha256'])
        states[o]=a
    return states

def parent_geometry(tree,raw):
    """Reproduce P's original centered joint tracker and the untouched NO backup."""
    import laspy
    if not isinstance(tree,str) or not tree:raise ValueError('String tree identifier required')
    if not isinstance(raw,bytes):raise TypeError('One LAZ member as bytes required')
    src=source(tree)
    centered=laspy.read(io.BytesIO(raw),laz_backend=laspy.LazBackend.Lazrs).xyz
    centered[:,:2]-=centered[:,:2].mean(axis=0)
    r=geo.profile(centered)
    r=(np.asarray(r[0]),r[1],float(r[2]),float(r[3]))
    tr=geo.trace(centered,r[2],src=='NO')
    aux=None
    if src=='NO':
        from stem_ports import no_geometry as no
        def read(name):
            if name!=no.TRAIN+'laz/'+tree+'.laz':raise ValueError('Unexpected member')
            return raw
        memory=SimpleNamespace(read=read)
        a,h,sem=no.measure(memory,tree)
        m=np.column_stack([a,np.full(len(a),h),np.full(len(a),sem)])
        aux=no.features(tree,no.newtrack(tree,memory,m))
    return dict(src=src,design=geo.design(r,tr,src,'regular'),R=r,T=tr,centered=centered,rescue=geo.apply,no_features=aux)

def geometry(tree,raw):
    # Decode once per measurement algorithm. No all-tree cache and no shared supervised inputs.
    return parent_geometry(tree,raw),s1.geometry(tree,raw)

def fold(o,features,state):
    p,f=features
    if state['outer']!=o or int(state['v4']['outer'])!=o:raise ValueError('Wrong outer state')
    if source(f['tree'])!=p['src']:raise ValueError('Wrong source')
    y=v4.predict(state['v4'],**p)
    return y,s1.fold_inputs(f,state,y)

def predict_fold(tree,raw,states,o):
    """Original held-out tree replay only. Never mix in a model trained on this tree."""
    return s1.predict_fold(o,fold(o,geometry(tree,raw),states[o])[1])

def predict(tree,raw,states):
    """Five complete suites averaged once on the common grid. Returns [height_m,diameter_m]."""
    if set(states)!=set(range(5)):raise ValueError('All five suites are mandatory')
    f=geometry(tree,raw)
    return s1.predict({o:fold(o,f,states[o])[1] for o in range(5)})
