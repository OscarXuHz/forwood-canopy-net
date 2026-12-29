"""J 的检验、训练、解码与无标签预测，不加载标签文件和折表。"""
from itertools import product
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from geometry_j import CHANNELS, shift, features, cloud


def gate(train,signatures,groups):
    plots=sorted(set(groups[t] for t in train))
    a=np.array([np.mean([signatures[t] for t in train if groups[t]==p],axis=0) for p in plots])
    scale=np.sqrt((a*a).sum(axis=0))
    b=a/np.where(scale>0,scale,1.)
    s=b.sum(0)
    k=int(np.argmax(np.abs(s)))
    # 双侧最大统计量，对称性允许固定第一个符号。
    signs=np.array([(1,*v) for v in product((-1,1),repeat=len(a)-1)],dtype=float)
    extreme=np.max(np.abs(signs@b),axis=1)
    p=float(np.mean(extreme>=abs(s[k])-1.e-10))
    consistent=int((a[:,k]*s[k]>0).sum())
    name=list(product([4,10],[-10,0,10],CHANNELS))[k]
    return dict(p_maxT=p,stat=float(s[k]),effect=float(a[:,k].mean()),peak=name,
                consistent=consistent,plots=len(plots),trees=len(train),signs=2**len(a),
                opened=p<=.05 and consistent>=.60*len(plots),
                contrasts=a.mean(0).tolist())


def hit(z,ref):
    r=np.asarray(ref)
    i=np.searchsorted(r,z-.05-1e-9)
    return ((i<len(r))&(r[i.clip(0,len(r)-1)]<=z+.05+1e-9)).astype(float)


def fit(train,ref,inputs):
    xx,yy,ww=[],[],[]
    for t in train:
        local,broad=inputs[t]
        z=np.arange(len(local))/100
        keep=z<=max(ref[t])+.05+1e-9
        xx.append(np.column_stack([local[keep],broad[keep]]))
        yy.append(hit(z[keep],ref[t]))
        ww.append(np.full(keep.sum(),150./keep.sum()))
    x,y,w=np.vstack(xx),np.concatenate(yy),np.concatenate(ww)
    mu=np.average(x,axis=0,weights=w)
    sd=np.maximum(np.sqrt(np.average((x-mu)**2,axis=0,weights=w)),.025)
    x=((x-mu)/sd).clip(-4,4)
    penalty=np.r_[np.full(local.shape[1],65.),np.full(broad.shape[1],30.)]
    def loss(coef):
        b=coef[:-1]
        logit=x@b+coef[-1]
        obj=(np.logaddexp(0,logit)-y*logit)@w+.5*b@(penalty*b)
        r=(expit(logit)-y)*w
        return obj,np.r_[x.T@r+penalty*b,r.sum()]
    result=minimize(loss,np.zeros(x.shape[1]+1),jac=True,method='L-BFGS-B',
                    options=dict(maxiter=400,ftol=1.e-12,gtol=1.e-6))
    assert result.success,result.message
    return dict(mu=mu,sd=sd,coef=result.x,iterations=result.nit,
                objective=result.fun,n_local=local.shape[1])


def probability(model,local,broad,negative=False):
    x=np.column_stack([shift(local,53) if negative else local,broad])
    b=model['coef']
    return expit(((x-model['mu'])/model['sd']).clip(-4,4)@b[:-1]+b[-1])


def decode(p):
    # 树均命中率对应的近似半 F1 代价。固定 11 cm 使 ±5 cm 窗口互斥。
    price=float(p.mean()/(1+p.mean()))
    n=len(p)
    v=np.zeros(n+1)
    take=np.zeros(n+1,dtype=bool)
    for i in range(1,n+1):
        best=p[i-1]-price+v[max(0,i-11)]
        if best>v[i-1]+1.e-12:
            v[i],take[i]=best,True
        else:
            v[i]=v[i-1]
    chosen=[]
    while n>0:
        if take[n]:
            chosen.append((n-1)/100)
            n-=11
        else:
            n-=1
    return chosen[::-1] or [int(np.argmax(p))/100]


def predict(g,model,comb,inputs=None):
    n=len(g['z'])
    if model is None:
        a=b=np.full(n,np.nan)
        main=negative=list(comb)
    else:
        l,r=features(g) if inputs is None else inputs
        a=probability(model,l,r)
        b=probability(model,l,r,True)
        main,negative=decode(a),decode(b)
    return dict(z_m=g['z'],x_axis_m=g['cx'],y_axis_m=g['cy'],wall_m=g['wall'],
                n_returns=g['points'].astype(np.int32),n_side=g['counts'][:,2].astype(np.int32),
                p_hit=a,p_shift=b,support=np.isfinite(a),
                J_m=np.array(main),shift_m=np.array(negative),comb_m=np.array(comb))


def infer(laz,model_file):
    """单棵无标签入口。只读指定 LAZ 和已交付的单个模型。"""
    from pathlib import Path
    with np.load(model_file,allow_pickle=False) as f:
        m=dict(f)
    return predict(cloud(Path(laz).read_bytes()),m if 'coef' in m else None,m['comb_m'])


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('laz')
    parser.add_argument('model')
    parser.add_argument('out')
    args=parser.parse_args()
    out=infer(args.laz,args.model)
    with open(args.out,'xb') as f:
        np.savez_compressed(f,**out)

