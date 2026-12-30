"""Calibrator inputs. Only the current cloud is visible to transform()."""
import numpy as np
from .path import shape
from .. import _metrics as metrics
from .refine import unitclip

GRID=np.array(metrics.grid(50.))                 # constant inference grid
SOURCES=tuple(metrics.SOURCES)
def transform(g,k):
    src=metrics.source(k)
    sparse=src=='NO'
    z=g['z']; d=g['D']; q=g['qual']; stats=g['stats']; H=float(g['H'])
    obs=g['obs']; Y=g['Y']; c=g['c']; qs=g['qs']; unc=g['unc']; sz=g['seed_z']
    db=float(g['db'])
    def value(h):return np.interp(h,np.r_[z,H],np.r_[d,0.])
    def interp(y):return np.interp(h,z,y)
    def local(y):return np.interp(h,z,y,right=0)
    def ctxt(y):return np.interp(h,sz,y,right=0)
    def norm(x):return np.linalg.norm(x,axis=-1)
    h=GRID
    t=unitclip(h/H)
    f=shape(h,H)
    D=value(h)
    Q=local(q)
    U=local(unc)*1e3
    V=unitclip((.49-Q)*2.)
    error=np.clip((obs-d)*1000,-55,55)
    dg=local(error)*unitclip(Q*4)
    C=g['context']; m=C[:,0]>0
    good=(q>(.115 if sparse else .24))&(z/H<.92)
    last=z[good].max(initial=0)
    dist=np.maximum(h-last,0)
    gap=np.abs(z[None,:]-h[:,None])
    nearest=np.min(np.where(good[None,:],gap,H),axis=1)
    before=np.maximum(0,h-2.)
    after=np.minimum(H,h+2.)
    slope=(value(before)-value(after))/np.maximum(.4,after-before)
    yrel=np.array([.13,.25,.38,.50,.62,.73,.84])
    anchors=value(H*yrel)
    # Screen returns spread out among branches. Use robust pooled widths and
    # characterize how early broad crown material appears along the stem.
    radius=C[:,8]
    crown=(radius>.52)&(sz>H*.16)&m
    crownfrac=np.sum(crown)/len(sz)
    crownwidth=np.quantile(radius[m],.88)
    up=(sz>H*.5)&m
    tipmotion=norm(Y[0,:2]-g['apex'])
    proxy=np.average(sz,weights=C[:,0])/H
    qmean=q[z<H*.38].mean()
    qhigh=q[z>=H*.5].mean()
    qdev=np.abs(error)*unitclip(q*3)
    dbh=value(1.3)
    taper_deviation=(D-db*f)*1000
    shape_dev=(anchors-db*shape(H*yrel,H))*1000
    root=np.exp(-np.maximum(0,h-.6)/1.05)
    gate=unitclip((H+1.-h)/1.8)
    # Fixed scales are dimensional priors, never estimated from a validation tree.
    scales=.010+.011*sparse
    a=np.clip((H-25)/6,-3,3)
    b=np.clip((db-.303)/.09,-3,3)
    slender=np.clip((db/H-.0117)/.0025,-3,3)
    top=unitclip((t-.43)/.45)
    weak=unitclip(U/16)
    flared=(value(.6)-value(1.3))/.025
    global_vars=[a,b,slender,(dbh-db)/.023,flared-1.,(crownfrac-.4)/.21,
        (crownwidth-1.65)/.87,(proxy-.54)/.28,(last/H-.68)/.22,
        (qmean-.56)/.34,(qhigh-.2)/.21,(tipmotion-.66)/.73,float(g['apex_spread'])/.42-.6,
        (np.log(float(g['N']))-13.3)/1.4,(np.average(qdev,weights=q+.001)-3)/5,
        *list(shape_dev/21.)]
    local_vars=[(t-.44)*2.6,t*t,root,root**4,np.exp(-h*.17),np.exp(-np.abs(h-H)/2.0),
        (h-11)/10,(D-.19)/.12,taper_deviation/19,(slope-.011)/.007,
        (value(h-.6)+value(h+.6)-2*D)/.006, (Q-.46)*2.,weak,top*V,
        np.clip((h-last)/H*4,-1,1),nearest/4.,dg/9,
        local(2*Y[:,2]-d)/scales*unitclip(Q*3), local(g['nonmono']-d)/.005,
        ctxt(g['wt']),ctxt(g['aq']),ctxt(np.log(1+C[:,0])/4-2),
        ctxt(C[:,7])/.85,ctxt(C[:,9])/1.3,ctxt(C[:,11]),local(norm(Y[:,3:5]))/.048,
        local(c[:,1,7]-.55)*2,local(c[:,1,13]-.55)*2,local(c[:,1,15]-.55)*2,
        local(c[:,1,12])/.012,local(np.log1p(c[:,1,14])/4-1.6)]
    for i in range(3):
        local_vars+=[local((c[:,i,2]*2-d)*unitclip(qs[:,i]*4))/scales,local(qs[:,i])]
    for i,bias in [(0,.013),(2,.005),(4,.013),(5,.003),(6,.005),(7,1.),(10,.19)]:
        local_vars.append(local(stats[:,i])/bias*unitclip(Q*5))
    pool=local(g['unpooled']-d)
    raw=local((g['shell']-d)*unitclip(g['support']*2))
    wall=local((g['wall']-d)*unitclip(g['support']*2))
    local_vars.extend([pool/.02,raw/.028,wall/.028,local(g['support'])])
    one=np.ones(len(h))
    loc=np.clip(np.column_stack(local_vars),-3,3)
    gl=np.clip(np.asarray(global_vars),-2.7,2.7)
    code=np.array([float(src==s) for s in SOURCES])
    x=np.c_[loc,np.tile(np.r_[gl,code*1.75],(len(h),1))]
    # A separate ridge basis with priors in mm. Local corrections are shrunk
    # near under-observed rings. Allow for different sensor and reference bias.
    rel=np.maximum(0,1-np.abs(t[:,None]-np.linspace(0,1,6)[None,:])/.2)
    v=unitclip(1.45*weak+.48*V)
    sh=np.clip(taper_deviation/20,-2.25,2.25)
    guided=np.clip(np.column_stack([a*one,b*one,slender*one,one*(crownfrac-.45)/.21,
             one*(crownwidth-1.7)/.87,one*(last/H-.68)/.23,one*(proxy-.5)/.26,
             one*(qmean-.6)/.32,one*shape_dev[1]/19,one*shape_dev[3]/19,one*shape_dev[4]/19,
             one*(dbh-db)/.022,one*(flared-1)]),-2.35,2.35)
    cross=np.column_stack([guided*factor[:,None] for factor in [one*1.65,root*2.55,
         v*2.8,np.sin(t*np.pi)*2.6,top*2.6]])
    # Detailed annulus contrasts and calibration terms, expressed in mm.
    details=[dg*.42,np.clip(sh*6,-15,15),sh*v*6.0,
        local(stats[:,2])*1000*unitclip(Q*4)*.85,local(stats[:,5])*1000*unitclip(Q*4),
        local(stats[:,6])*1000*unitclip(Q*4)*.7,(slope-.011)*420,root*(flared-1)*6.,
        np.clip(value(h-.6)+value(h+.6)-2*D,-.02,.02)*240,
        np.clip(local(2*Y[:,2]-d),-.035,.035)*160*unitclip(Q*4)]
    for i in range(3):
        details.append(local(np.clip(c[:,i,2]*2-obs,-.023,.023)*unitclip(qs[:,i]*4))*410)
    details.extend([pool*490, raw*235, wall*210])
    detail=np.clip(np.column_stack(details),-22.,22.)
    core=np.c_[one*9.,rel*7.,root*9.,root**4*8.,v*7.,(Q-.44)*7.,weak*5.,
               np.exp(-np.abs(h-H)/1.2)*8.,np.clip(dist/6,0,1)*7.,detail,loc[:,19:31]*1.6]
    shared=np.c_[core,cross]
    separate=np.c_[core,cross*.67]
    B=np.c_[shared*.88,*[separate*c0 for c0 in code]]*gate[:,None]
    assert np.isfinite(B).all() and np.isfinite(x).all()
    return dict(x=x,B=B,physical=D*1000,H=H,gate=gate,U=U,Q=Q)
