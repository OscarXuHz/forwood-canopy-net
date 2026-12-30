"""Use the retained renewal model for every Finnish scan."""
from support import *
import infer
@lru_cache(None)
def network():
    infer.settings()
    return infer.load_model(SRC/'fi')
def run(t):
    result,_=infer.predict_laz(network(),t,member(t,TEST))
    store('FI/'+t+'.npz',**result)
    return len(result['p'])
if __name__=='__main__':
    batch(run,[t for t in QUERY if source(t)=='FI'])
