"""Refit the original unweighted P model on all 156 training trees."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'canopy_fusion_C2'))
import numpy as np
from common import ids,zip_path,train_prefix,guard,source,mp,ProcessPoolExecutor,os
from geometry import xyz
from labels import truth
from pnet.geometry import features
from pnet.common import targets
from pnet.learn import fit
import io,zipfile
def feature(t):
    assert t in ids and not guard()
    with zipfile.ZipFile(zip_path) as z:raw=z.read(train_prefix+'laz/'+t+'.laz')
    x,dims=features(xyz(io.BytesIO(raw)),t,source(t))
    assert list(dims)==[10,78,183]
    return x
if __name__=='__main__':
    assert __debug__ and not guard() and not Path('pnet.npz').exists()
    with ProcessPoolExecutor(min(5,len(os.sched_getaffinity(0))),mp_context=mp.get_context('fork')) as pool:
        X=dict(zip(ids,pool.map(feature,ids),strict=True))
    print('P geometry complete',len(X))
    ref=truth(ids)
    y={t:targets(len(X[t]),ref[t]) for t in ids}
    out=fit(ids,X,y,'P',183)
    assert int(out['random_seed'])==406614556
    np.savez('pnet.npz',**out)
    print('P refit complete',len(out))
