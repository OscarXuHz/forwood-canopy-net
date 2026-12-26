"""逐树建模，并以相同树折和整来源划分复核。"""
import json,sys,resource,time
import numpy as np
from dataset import Data
from baseline import comb
from metrics import whorls,stems,SOURCES,source,interpolate
from submission import package
from geometry import profile,peaks
from cylinder import trace
from robust import kernel,smooth
from shape import design,model_for,apply_model


def infer(data,R,T,ids,valid):
    results={}
    for s in SOURCES:
        test=sorted(k for k in valid if source(k)==s)
        if not test:continue
        train=sorted(set(ids)-set(valid))
        own=[k for k in train if source(k)==s]
        train=own or train
        assert not set(test)&set(train)
        F={k:design(R[k],T[k],s,'regular') for k in train+test}
        if s=='SE':
            m=model_for(train,data,F,.4,'regular')
            for k in test:results[k]=apply_model(m,F[k])
        else:
            m=kernel(train,data,F,.008 if s=='FI' else .06,'regular')
            for k in test:results[k]=smooth(m,F[k],.55 if s=='FI' else 1.7)
    return results


def run(path):
    data=Data(path)
    R,T={},{}
    start=time.monotonic()
    for fold,files in data.files.items():
        for k in sorted(files):
            a=data.cloud(fold,k)
            R[k]=profile(a)
            T[k]=trace(a,R[k][2],source(k)=='NO')
            del a
            if len(R)%20==0:print('trees',len(R),round(time.monotonic()-start,2),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    ids=sorted(data.stems)
    groups=[[k for k in ids if source(k)==s] for s in SOURCES]
    for split,folds in [('tree5',[sum([g[i::5] for g in groups],[]) for i in range(5)]),('LOSO',groups)]:
        pred={}
        for val in folds:
            assert not set(val)&set(pred)
            pred.update(infer(data,R,T,ids,val))
        assert set(ids)==set(pred)
        print(split,json.dumps(stems(data.stems,pred)),flush=True)
        for s,g in zip(SOURCES,groups):
            err=[]
            for k in g:
                for z,d in pred[k]:
                    truth=interpolate(data.stems[k],z)
                    if truth is not None and .4<=z/R[k][2]<.8:err.append(1000*(d-truth))
            print(split,s,'middle',len(err),np.mean(np.square(err))**.5,np.mean(err),flush=True)
    from branches import train_predict
    test=sorted(data.files['test'])
    package('canopy_net.zip',test,train_predict(R,data,test),infer(data,R,T,ids,test),{k:R[k][2] for k in test})

if __name__=='__main__':run(sys.argv[1])
