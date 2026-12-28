from config import *
from design import maps
from geometry import estimate,baseline
from inference import Estimator
import models as M
import io,laspy

def make(k):
    with zipfile.ZipFile(ZIP) as z:
        x=laspy.read(io.BytesIO(z.read(BASE+'laz/'+k+'.laz')),laz_backend=laspy.LazBackend.Lazrs).xyz
    d=estimate(x);d['grid'],d['base']=baseline(d);d['npts']=len(x)
    np.savez('maps/'+k+'.npz',**maps({a:np.asarray(v) for a,v in d.items()},k))
    return len(x)
def load(k):
    with np.load('maps/'+k+'.npz',allow_pickle=False) as f:return dict(f)
def query(k):
    with zipfile.ZipFile(ZIP) as z:
        grid,y,_=est.cloud(k,io.BytesIO(z.read(TEST+'laz/'+k+'.laz')))
    assert np.all(np.isfinite(y)) and 0<=y.min()<=y.max()<2
    np.savez('pred/'+k+'.npz',z=grid,p=y)
    return len(grid)
if __name__=='__main__':
    if sys.argv[1]=='train':
        from targets import read_refs,pairs
        Path('maps').mkdir();batch(make,IDS)
        st=M.fit({k:load(k) for k in IDS},read_refs(IDS),pairs)
        np.savez_compressed('model.npz',**st)
        dump('models.json',dict(full=fingerprint(st)))
        print('full model',sha('model.npz'),flush=True)
    else:
        assert sys.argv[1]=='infer'
        est=Estimator(HERE/'stem_rule.json','model.npz')
        Path('pred').mkdir()
        batch(query,ids_from_zip())
