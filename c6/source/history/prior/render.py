"""Run the locked Finnish and Swedish predictors and carry forward unchanged files and rows."""
import sys,zipfile,json,io,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'canopy_fusion_C2'))
from common import *
import numpy as np,torch,expected
from geometry import xyz,transform
from views import variants,alter
from net import curves,new,kind,tensors
from pnet.geometry import features
from pnet.learn import predict
base,l_dir,p_file=map(Path,sys.argv[1:])
rules=json.loads((root/'deploy.json').read_text())
prefix='ST_WhorlDetection_StemEstimation/test/laz/'
cache={}
def load(m,i):
    if (m,i) not in cache:
        params=torch.load(l_dir/(m+str(i)+'.pt'),map_location='cpu',weights_only=True)
        assert params['method']==m and (params['train'],params['hold'])==members((i,))
        net=new(m)
        net.load_state_dict(params['state'])
        cache[m,i]=net.eval()
    return cache[m,i]
@torch.no_grad()
def run(k):
    s=source(k)
    assert not guard() and s in ('FI','SE') and rules[s]['option']['method']=='K'
    with zipfile.ZipFile(zip_path) as d:cloud=xyz(io.BytesIO(d.read(prefix+k+'.laz')))
    x,dims=features(cloud,k,s)
    p=predict(p_model,x)[:,0]
    grids={};data={m:{} for m in 'CDFGHN'}
    for v in ('O','H1','H2'):
        f=transform(alter(cloud,v),s)
        assert f is not None
        grids[v]=f['z']
        for m,a in data.items():
            if v in variants(m):a[v]=tensors(f,kind(m))
    z=np.arange(int(np.ceil(cloud[:,2].max()*100))+1)/100
    assert np.max(abs(z-grids['O']))<1.e-12 and len(p)==len(z)
    parts={m:np.stack([curves(m,load(m,i),grids,a)[0] for i in range(5)]) for m,a in data.items()}
    l=np.mean([parts[m].mean(axis=0,dtype='f8').astype('f') for m in 'CDFGHN'],axis=0,dtype='f8')
    q=.5*(l+p)
    assert np.all((q>=0)&(q<=1))
    h=expected.decode(z,q,rules[s]['model'])
    assert h and np.all(np.diff(h)>=.1-1e-9)
    np.savez(Path('evidence')/(k+'.npz'),z=z,p=p,l=l,q=q,**parts)
    return b''.join(f'{k},{height:.6f},{i}\n'.encode() for i,height in enumerate(h,1))
if __name__=='__main__':
    assert __debug__ and not guard()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    assert hashlib.sha256(base.read_bytes()).hexdigest()=='57d4a19fae909fa6f45f8b6b79cd196be2d433b10d5bc2b7b542345fce7112ac'
    assert rules['NO']=={'method':'C2'}
    with zipfile.ZipFile(base) as a:
        stem=a.read('stem_references.csv')
        header,*rows=a.read('branch_references.csv').splitlines(keepends=True)
    with zipfile.ZipFile(zip_path) as d:trees=sorted(Path(n).stem for n in d.namelist() if n.startswith(prefix) and n.endswith('.laz'))
    assert len(trees)==len(set(trees))==64
    saved={}
    for line in rows:
        k=line.split(b',',1)[0].decode()
        if source(k)=='NO':saved[k]=saved.get(k,b'')+line
    run_ids=[k for k in trees if source(k)!='NO']
    assert len(saved)==7 and len(run_ids)==57
    with np.load(p_file,allow_pickle=False) as f:p_model=dict(f)
    Path('evidence').mkdir()
    with ProcessPoolExecutor(min(6,len(os.sched_getaffinity(0))),mp_context=mp.get_context('fork')) as pool:
        saved.update(dict(zip(run_ids,pool.map(run,run_ids),strict=True)))
    branch=header+b''.join(saved[k] for k in trees)
    with zipfile.ZipFile('canopy_fusion_C3.zip','x') as a:
        for name,b in [('branch',branch),('stem',stem)]:
            a.writestr(zipfile.ZipInfo(name+'_references.csv'),b,compress_type=zipfile.ZIP_DEFLATED)
    print('recomputed 57 trees, retained 7 Norwegian trees and all diameters')
