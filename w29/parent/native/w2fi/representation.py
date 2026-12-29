"""Single-tree, label-free representation for both source and target domains."""
from .features import geometry,features
from .common import *
from scipy import ndimage as ndi
def matrix(p):
    s,q,rad,surf,nodes,shoots,groups=data=geometry(p)
    local,names,_=features(data,'FI')
    assert names[0]=='se'
    local=local[:,1:];names=names[1:]
    n=len(s)
    # Shift adjacent annuli along candidate branch slopes and measure agreement in azimuth.
    def angular(x,h=.95):
        return ndi.gaussian_filter(np.log1p(x),[h,.85],mode=['nearest','wrap'])
    bands=[angular(rad[:,:,j],1.1+.30*(j-4)) for j in range(4,10)]
    context={}
    for band,x in enumerate(bands,4):
        total=x.sum(axis=1)
        context[f'ann{band}/concentration']=np.sum(x**2,axis=1)/(total**2+.25)
        dx=x-np.roll(x,2,axis=0);dx[:2]=0
        context[f'ann{band}/turnover']=np.abs(dx).sum(axis=1)
        context[f'ann{band}/opposite']=np.minimum(x,np.roll(x,24,axis=1)).max(axis=1)
        context[f'ann{band}/dominance']=x.max(axis=1)
    for k,slope in enumerate([-.85,-.5,-.25,0.,.22,.45,.73,1.08]):
        v=[b[(np.arange(n)+int(round(slope*d))).clip(0,n-1)] for d,b in zip((.9,1.8,3.8,8.5,20,40),bands)]
        near=np.sqrt((v[0]+v[1])*v[2])
        med=np.sqrt((v[1]+v[2])*v[3])
        outer=np.sqrt((v[2]+v[3])*v[4])
        line=np.minimum(near,med)+.6*np.minimum(med,outer)+.3*np.minimum(outer,v[-1])
        top=np.maximum.reduce([np.roll(line,i,axis=1) for i in [-2,-1,0,1,2]])
        peaks=np.where(top==line,line,0.)
        rank=np.partition(peaks,-3,axis=1)[:,-3:]
        for j,r in enumerate((near,med,outer,line)):
            context[f'path{k}.{j}/peak']=r.max(axis=1)
            context[f'path{k}.{j}/sum']=r.sum(axis=1)
        context[f'path{k}/rest']=rank.sum(axis=1)-rank.max(axis=1)
        context[f'path{k}/contrast']=line.sum(axis=1)-ndi.gaussian_filter1d(line.sum(axis=1),12)
    X=np.column_stack([local,*context.values()]).astype('f')
    # Local standardisation uses only this unlabelled scan. No domain feature/batch statistics.
    a=np.arcsinh(X/np.maximum(X.std(axis=0),1.e-5))
    b=(a-a.mean(axis=0))/np.maximum(.075,a.std(axis=0))
    z=np.arange(n)/100
    absolute={'metres':z/14,'from_top':(z[-1]-z)/14,'radius_m':s[:,2]*7,'support':q,
              'scale':np.full(n,z[-1]/24),'raw_return':np.log1p(rad.sum(axis=(1,2)))/5}
    columns=names+list(context)+list(absolute)
    x=np.ascontiguousarray(np.column_stack([b.clip(-5,5),*absolute.values()]),np.float32)
    assert x.shape==(1+int(np.ceil(float(p[:,2].max())*100)),len(columns))
    assert len(set(columns))==len(columns) and np.isfinite(x).all()
    return x,columns,dict(axis_fraction=float(np.mean(q>.15)),retained=int(shoots['keep'].sum()),
                           groups=len(groups),trajectories=len(shoots['id']))
