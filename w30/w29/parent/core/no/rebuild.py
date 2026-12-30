"""Use one fixed Norwegian BD decision with the inherited fitted B model."""
from support import *
import predict,decision
def run(t):
    model=SRC/'no/model'
    a=predict.infer(member(t,TEST),model)
    a['M_points']=a['points']
    bd,_,_,_=decision.discrete(a['q_B'],read(model/'calibration.json')['B'])
    a['points']=bd/100.
    assert len(bd) and np.all(np.diff(bd)>=11)
    store('NO/'+t+'.npz',**a)
    return len(bd)
if __name__=='__main__':
    batch(run,[t for t in QUERY if source(t)=='NO'])
