"""Frozen prediction path. Opens training references and unlabeled test LAZ only."""
from common import *
import io,csv,hashlib,zipfile
import numpy as np, torch
from geometry import xyz, transform
from views import variants, views, alter
from net import curves,new,kind,tensors
import method_j,geometry_j,expected,decode
rule=json.loads(Path(__file__).with_name('deploy.json').read_text())
base=Path(sys.argv[1])
weights=Path(sys.argv[2])
test='ST_WhorlDetection_StemEstimation/test/laz/'
cache={}

def train_no():
    ts=sorted(k for k in F['groups'] if source(k)=='NO')
    assert len(ts)==33
    ref={k:[] for k in ts}
    with zipfile.ZipFile(zip_path) as z:
        for row in csv.DictReader(io.StringIO(z.read(train_prefix+'branch_references.csv').decode('utf-8-sig'))):
            if row['TreeID'] in ref:ref[row['TreeID']].append(float(row['Z']))
        sig={};inputs={}
        for k in ts:
            if guard():raise RuntimeError('guard')
            ref[k].sort()
            g=geometry_j.cloud(z.read(train_prefix+'laz/'+k+'.laz'))
            sig[k]=geometry_j.signature(g,ref[k])[0]
            inputs[k]=geometry_j.features(g)
    gate=method_j.gate(ts,sig,F['groups'])
    assert gate['opened'] and rule['NO']['method']=='J'
    print('NO full training gate',gate['p_maxT'],gate['consistent'],gate['plots'])
    model=method_j.fit(ts,ref,inputs)
    np.savez('north.npz',train=np.asarray(ts),**model)
    return model

def model(m,i):
    if (m,i) not in cache:
        params=torch.load(weights/(m+str(i)+'.pt'),map_location='cpu',weights_only=True)
        assert params['method']==m and (params['train'],params['hold'])==members((i,))
        net=new(m)
        net.load_state_dict(params['state'])
        cache[m,i]=net.eval()
    return cache[m,i]

@torch.no_grad()
def fused(p,s):
    c=rule[s]
    rec=c['a']['recipe']
    assert rec==('CD' if s=='FI' else 'BCD') and decode.MAIN=='CDFGHN'
    grids={};data={m:{} for m in sorted(set(rec+decode.MAIN))}
    for v in ('O','H1','H2'):
        f=transform(alter(p,v),s)
        assert f is not None
        grids[v]=f['z']
        for m,a in data.items():
            if v in variants(m):a[v]=tensors(f,kind(m))
    z=grids['O']
    parts={m:np.stack([curves(m,model(m,i),grids,a)[0] for i in range(5)]) for m,a in data.items()}
    a=np.mean([parts[m].mean(axis=0,dtype='f') for m in rec],axis=0,dtype='f8')
    l=np.mean([parts[m].mean(axis=0,dtype='f8').astype('f') for m in decode.MAIN],axis=0,dtype='f8')
    q=(a+l)*.5
    if c['method']=='A':
        heights=decode.decode(z,{m:q for m in rec},c['a'])
    else:
        assert c['method']=='K'
        heights=expected.decode(z,q,c['model'])
    return heights,dict(z=z,p=q,**parts)

def predict(k):
    assert not guard()
    with zipfile.ZipFile(zip_path) as z:raw=z.read(test+k+'.laz')
    s=source(k)
    if s=='NO':
        pred=method_j.predict(geometry_j.cloud(raw),north,[])
        heights=pred['J_m']
        record=dict(z=pred['z_m'],p=pred['p_hit'])
    else:
        heights,record=fused(xyz(io.BytesIO(raw)),s)
    assert len(heights) and np.isfinite(heights).all() and np.all(np.diff(heights)>0)
    assert np.all((record['p']>=0)&(record['p']<=1))
    np.savez(Path('evidence')/(k+'.npz'),**record)
    return heights

if __name__=='__main__':
    assert __debug__ and not guard()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert hashlib.sha256(base.read_bytes()).hexdigest()=='156d2450f863060ae89ebc0a329b71a94f55c2f5a61da66c72d2a9f369fde83e'
    with zipfile.ZipFile(base) as archive:stem=archive.read('stem_references.csv')
    with zipfile.ZipFile(zip_path) as d:trees=sorted(Path(n).stem for n in d.namelist() if n.startswith(test) and n.endswith('.laz'))
    assert len(trees)==len(set(trees))==64
    north=train_no()
    Path('evidence').mkdir()
    with ProcessPoolExecutor(min(6,len(os.sched_getaffinity(0))),mp_context=mp.get_context('fork')) as pool:
        results=dict(zip(trees,pool.map(predict,trees),strict=True))
    branch='TreeID,Z,whorl_number\n'+''.join(f'{k},{h:.6f},{j}\n' for k,heights in results.items() for j,h in enumerate(heights,1))
    with zipfile.ZipFile('canopy_fusion_C2.zip','x') as out:
        for name,b in [('branch',branch.encode()),('stem',stem)]:
            out.writestr(zipfile.ZipInfo(name+'_references.csv'),b,compress_type=zipfile.ZIP_DEFLATED)
    print('predicted',len(results),'trees')
