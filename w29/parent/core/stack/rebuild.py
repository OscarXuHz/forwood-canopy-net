"""Rebuild the retained stack. Its historical mixing coefficients are fixed."""
from support import *
from design import maps
from geometry import estimate,baseline
from inference import Estimator
import models as M
import laspy

def make(k):
    x=laspy.read(io.BytesIO(member(k,BASE)),laz_backend=laspy.LazBackend.Lazrs).xyz
    d=estimate(x)
    d['grid'],d['base']=baseline(d)
    d['npts']=len(x)
    store('maps/'+k+'.npz',**maps({a:np.asarray(v) for a,v in d.items()},k))
    return len(x)
@lru_cache(None)
def estimator():
    return Estimator(SRC/'stack/stem_rule.json','stack/model.npz')
def query(t):
    grid,y,components=estimator().cloud(t,io.BytesIO(member(t,TEST)))
    assert 0<=y.min()<=y.max()<2 and np.array_equal(grid,np.arange(len(y))/10)
    store('stack/'+t+'.npz',z=grid,p=y,components=components)
    return len(y)
if __name__=='__main__':
    if sys.argv[1]=='fit':
        from targets import read_refs,pairs
        batch(make,IDS)
        st=M.fit({k:load('maps/'+k+'.npz') for k in IDS},read_refs(IDS),pairs)
        store('stack/model.npz',**st)
        guard()
    else:
        assert sys.argv[1]=='predict'
        batch(query,QUERY)
