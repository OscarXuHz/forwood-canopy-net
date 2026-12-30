import numpy as np
from metrics import SOURCES,source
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


