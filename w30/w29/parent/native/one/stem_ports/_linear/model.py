"""Fixed L and K residual calibrators and label-free prediction."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist
from .seed import sub_seed
from .geometry import C,shape
from .._metrics import source

CANDIDATES=('J','L','K')
ALL=('B',*CANDIDATES)
TOL=.00010


def features(k,a):
    def get(name): return a[:,C[name]]
    def smooth(v,s=.55): return gaussian_filter1d(v,s*10.,mode='nearest')
    z,d=get('z'),get('J')
    h=get('height')[0]
    t=np.minimum(1.,z/h)
    one=np.ones(len(z))
    s=source(k)
    no=one*(s=='NO')
    se=one*(s=='SE')
    # Scales express engineering priors; no validation-cloud averages.
    f=shape(z,h)
    dbh=d[7]
    prior=get('prior')
    taper=get('taper')
    low=(z>1.9)&(z<min(5.1,.34*h))
    trunk=np.median(d[low]/f[low]) if low.any() else dbh
    support=smooth(get('support'))
    scatter=smooth(np.minimum(get('scatter'),.072 if s=='NO' else .016))/(.045 if s=='NO' else .01)
    inside=smooth(get('inside'))
    outside=smooth(get('outside'))
    uneven=smooth(get('imbalance'))
    close=smooth(get('close_share'))
    width=smooth(np.minimum(get('span'),3.))
    shell=smooth(get('log_shell'))
    logn=smooth(get('log_density'))
    tilt=np.hypot(*[np.gradient(smooth(get(c),.68),.10) for c in ('x','y')])
    loss=np.clip(1.12-support-.35*close,0.,1.)
    gap=(dbh*f-d)/.042
    base_offset=(prior-dbh*f)/.022
    low_offset=(trunk-dbh)*f/.026
    drel=(taper-d)/.015
    size=(dbh-.30)/.10
    height=(h-25.)/6.
    flare=np.exp(-(z-.6)/.8)
    belly=4*t*(1-t)
    upper=np.maximum(t-.6,0)*2.5
    gradient=smooth(np.gradient(d,.1),.66)
    crown=(z>.4*h)&(z<.9*h)
    bulk=np.mean(width[crown])
    aspect=(dbh/h-.012)/.004
    nearbase=(z>1)&(z<min(6.,.3*h))
    vis0=np.mean(support[nearbase])
    inside0=np.mean(inside[nearbase])
    dn0=np.mean(logn[nearbase])
    # Ridge features include explicit diameter contrasts in metres, so
    # regularisation need not learn an entire regional taper from scratch.
    main=np.column_stack([
        2.2*gap, 1.45*np.minimum(gap,0.), gap*loss, gap*(t-.5),
        base_offset,low_offset,low_offset*t,.8*drel,.7*drel*loss,
        (d-.20)/.145, (t-.5)*3, belly, upper, flare, flare*size,
        height*f*.66, size*f*.8, height*belly*.7,size*belly*.75,
        aspect*f*.55, (z-12.)/12., (h-z)/21.,
        (support-.5)*2, (uneven-.3)*1.4,(inside-.13)*3,(outside-.28)*2,
        (scatter-.52)*1.5, (shell-5.)/3., (width-1.)*.55,
        (logn-8.)/3.,(close-.5),np.clip(tilt,0.,.13)*5.,
        np.clip(gradient+.01,-.03,.03)*28., (get('log_total')-13.)*.32*f,
        (bulk-1.5)*.7*f,(vis0-.5)*1.25*f,(inside0-.12)*3.*f,(dn0-8.)*.24*f,
        (scatter-.5)*belly, inside*belly*2, outside*belly,loss*belly,
        loss*np.minimum(gap,0.), (logn-8.)*upper*.35
    ])
    regional=np.column_stack([one*2.2, (t-.5)*2.5, belly*1.5, upper, flare, size*f,
                              height*f,.75*size*belly,.7*height*belly,
                              gap*1.4,base_offset,low_offset,drel*.72,
                              (support-.45)*1.65,(inside-.16)*2.4,
                              (outside-.25)*1.6,(close-.4)*.9,(scatter-.55)*1.4,
                              (bulk-1.4)*.5*f,(dn0-7.)*.23*f])
    X=np.column_stack([one,main,regional*no[:,None],regional*se[:,None]])
    V=np.column_stack([t*4.,np.clip(gap,-3,2)*.78,support*1.7,inside*1.8,outside*1.35,uneven,
                       scatter,close*.68, width*.32,(d-.2)/.15,.65*height*one,.65*size*one,
                       no*2.,se*1.4])
    return np.clip(X,-7,7),np.clip(V,-5,5)


def design(x,v,basis):
    if not basis: return x
    dist=cdist(v,np.asarray(basis),'sqeuclidean')
    return np.column_stack([x,1.85*np.exp(-dist/(2*1.42**2))])


def predict(k,a,model,fv=None):
    name=model['method']
    if name in ('J','B'): return a[:,C[name]].copy()
    x,v=fv if fv is not None else features(k,a)
    z,d=a[:,C['z']],a[:,C['J']]
    h=a[0,C['height']]
    raw=design(x,v,model['basis'])@np.asarray(model['coef'])
    delta=gaussian_filter1d(raw,5.5 if source(k)=='NO' else 3.5,mode='nearest')
    limit=(.082 if source(k)=='NO' else .039)+.86*abs(d-d[7]*shape(z,h))
    delta=np.clip(delta,-limit,limit)
    corrected=np.clip(d+delta,0.,.88)
    # Smooth out implausible rises by averaging upper and lower monotone
    # envelopes. Keep half the original local signal near the ground.
    falling=.5*(np.minimum.accumulate(corrected)+np.maximum.accumulate(corrected[::-1])[::-1])
    blend=np.where(z<2.,.50,.79)
    final=corrected*(1-blend)+falling*blend
    final[z>h]=np.interp(h,z,final)*(z[-1]-z[z>h])/(z[-1]-h)
    return final
