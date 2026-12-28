from common import *
from geometry import generate,transform,xyz
from train import fit,load,Detector,tensors,predict
import torch,io
def learn(job):
    method,h=job
    load(method)
    status=fit(job)
    print(method,h,status[0],flush=True)
    return method,h
def state(method,i):
    ck=torch.load('weights/'+method+str(i)+'.pt',map_location='cpu',weights_only=True)
    assert (ck['train'],ck['hold'])==members((i,))
    return ck['state']
def query(k):
    with zipfile.ZipFile(ZIP) as z:
        x=transform(xyz(io.BytesIO(z.read(TEST+'laz/'+k+'.laz'))),source(k))
    curves=[]
    for m in ('C','D'):
        inputs=tensors(x,m)
        det=Detector(m);ps=[]
        for i in range(5):
            det.load_state_dict(state(m,i));ps.append(predict(det,inputs))
        curves.append(np.mean(ps,axis=0,dtype=np.float32))
    q=np.mean(curves,axis=0,dtype=np.float64)
    assert np.isfinite(q).all() and 0<=q.min()<=q.max()<=1
    np.savez('pred/'+k+'.npz',z=x['z'],p=q)
    return len(q)
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if sys.argv[1]=='train':
        for name in ('weights','feat','raw'):Path(name).mkdir()
        batch(generate,ids)
        batch(learn,[(m,h) for h in holds for m in ('C','D')])
        dump('models.json',{m+str(i):fingerprint({k:v.numpy() for k,v in state(m,i).items()}) for i in range(5) for m in ('C','D')})
    else:
        assert sys.argv[1]=='infer'
        Path('pred').mkdir();batch(query,[k for k in ids_from_zip() if source(k)=='FI'])
