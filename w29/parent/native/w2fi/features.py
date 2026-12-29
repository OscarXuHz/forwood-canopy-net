"""Multi-scale evidence at each integer centimetre, from a single point cloud."""
from .branches import *
def blur(x,sig):
    return ndi.gaussian_filter1d(x,sig,axis=0,mode='nearest')
def features(data,source):
    s,q,radial,surf,nodes,b,groups=data
    n=len(q)
    base={};extra={}
    z=np.arange(n)/100
    # No planar position, group, tree ID or scan-order fields are fitted.
    base.update(se=np.full(n,source=='SE'),z=z,relative=z/z[-1],remaining=z[-1]-z,
                radius=s[:,2],coverage=q,bark_dispersion=surf.std(axis=1),
                curvature=np.linalg.norm(blur(s[:,:2],10)-blur(s[:,:2],42),axis=1),
                taper=blur(s[:,2],32)-s[:,2])
    def profile(bucket,name,x,full=1):
        short=blur(x,1.8)
        middle=blur(x,4.8)
        context=blur(x,21)
        bucket[name]=short
        bucket[name+'_mid']=middle
        bucket[name+'_contrast']=middle-context
        if full:
            bucket[name+'_base']=context
            bucket[name+'_edge']=short-middle
            bucket[name+'_up']=np.roll(middle,-6)
            bucket[name+'_down']=np.roll(middle,6)
            bucket[name+'_up'][-6:]=middle[-1]
            bucket[name+'_down'][:6]=middle[0]
    # Per-slice measurements of occupied arcs and local density in radial bands.
    core=np.sum(radial[:,:,1:4],axis=2)
    boundary=radial[:,:,3]+radial[:,:,4]
    a=np.sum(core,axis=1)
    profile(base,'stem_count',np.log1p(a))
    profile(base,'stem_arc',np.mean(core>0,axis=1))
    profile(base,'bark_load',np.log1p(np.max(boundary,axis=1)),0)
    for name,lo,hi in [('inside',0,2),('rough',3,5),('stub',4,6),('bud',5,7),('twig',6,8),('shoot',7,9),('crown',9,10)]:
        x=radial[:,:,lo:hi].sum(axis=2)
        profile(base,name+'_count',np.log1p(x.sum(axis=1)),lo in (4,5,6,7))
        profile(base,name+'_arc',np.log1p((x>0).sum(axis=1)),0)
        profile(base,name+'_relative',np.log1p(x.sum(axis=1)/(a+4)),0)
    # Local component peaks without following branches.
    k=nodes[:,1];h=nodes[:,2]*100
    for j,(lo,hi) in enumerate([(0,2),(2,4),(4,7)]):
        sel=(k>=lo)&(k<hi)
        for name,w in [('cc',np.minimum(1,nodes[:,8]/5)),('dense',np.log1p(nodes[:,8]))]:
            profile(base,name+str(j),np.log1p(events(n,h[sel],w[sel],1.25)),0)
    # Surface patches that protrude relative to their immediate vertical neighbourhood.
    bark=radial[:,:,1:6].sum(axis=2)
    num=radial[:,:,3]*.004+radial[:,:,4]*.009+radial[:,:,5]*.017-radial[:,:,1]*.013
    residual=blur(num,1.1)/(.55+blur(bark,1.1))-blur(num,12)/(1+blur(bark,12))
    profile(base,'scar_peak',residual.max(axis=1))
    profile(base,'scar_area',np.maximum(0,residual-.0015).sum(axis=1))
    profile(base,'scar_rough',np.std(residual,axis=1),0)
    # Independent shoot features at multiple plausible contact heights.
    sel=b['keep']
    h=b['root']*100
    power=b['power']*sel
    strength=power**2
    robust=(b['length']>=.035)&(b['support']>=3)
    anchored=b['entry']<.028
    def add(name,x,w,full=False):
        tight=events(n,x,w,2.15)
        broad=events(n,x,w,5.2)
        local=blur(broad,24)
        extra[name+'_tight']=tight
        extra[name+'_broad']=broad
        extra[name+'_contrast']=broad-local
        if full:
            extra[name+'_rel']=broad/(.085+local)
            extra[name+'_context']=local
            extra[name+'_prior']=events(n,x-5,w,3.2)
            extra[name+'_post']=events(n,x+5,w,3.2)
    add('root',h,power,True)
    add('confidence',h,strength,True)
    add('stub',h,power*~robust*anchored)
    add('anchored',h,strength*anchored)
    add('occluded',h,power*~anchored)
    add('continuation',h,power*robust,True)
    add('long',h,power*(b['length']>.12))
    add('upright',h,strength*(b['slope']>.30))
    add('downward',h,strength*(b['slope']<-.12))
    add('width',h,power*np.clip(b['width']/.015,0,1.5))
    add('return',h,power*np.log1p(b['count']))
    add('fit',h,strength*b['straight']*b['compact'])
    add('gap',h,strength*(b['gap']>0))
    add('visible',h,strength*b['visible'])
    add('short',h,power*b['short'])
    add('hidden',h,power*b['hidden'])
    add('strong',h,strength*(b['power']>.70),True)
    add('rich',h,strength*(b['rich']>=4),True)
    add('extreme',h,strength*(b['depth']>.22)*(b['entry']<.025))
    add('proximal',h,strength*np.log1p(b['proximal']))
    add('rejected',h,b['power']*(~sel))
    add('first',b['first']*100,strength,True)
    add('axial',h-100*b['slope']*b['radius']*.65,strength,True)
    add('partial',h-100*b['slope']*b['radius']*.23,strength,True)
    add('outward',h+3*b['slope'],strength)
    for sig in (2.8,5.5):
        w=events(n,h,power,sig)
        u=events(n,h,power*np.cos(b['angle']),sig)
        v=events(n,h,power*np.sin(b['angle']),sig)
        extra['dispersion'+str(sig)]=np.maximum(0,w-np.hypot(u,v))
        extra['resultant'+str(sig)]=np.hypot(u,v)/(.10+w)
    gh,cnt,total,best,second,third,sd,diversity,force,median,slope,extension,vis=groups.T
    for label,ww in [('force',force),('best',best),('second',second),('third',third),('support',total),
                     ('coherence',force/(1+sd)),('spread',sd*force),('count',cnt*force),
                     ('diverse',diversity*force),('reach',extension*force),('visible',vis*force)]:
        add('group_'+label,gh,ww,label in ('force','second','support'))
    add('group_median',median,force)
    add('group_low',gh-4*slope,force)
    # Neighbouring whorl evidence, without a fixed spacing assumption.
    for name,bucket in [('bud_count',base),('confidence_broad',extra),('group_force_broad',extra)]:
        v=bucket[name]
        mx=ndi.maximum_filter1d(v,23)
        for sign in (-1,1):
            for d in (21,42):
                j=np.clip(np.arange(n)+sign*d,0,n-1)
                bucket[name+'_neighbour'+str(d*sign)]=mx[j]
    cols=list(base)+list(extra)
    mat=np.asarray(np.column_stack([*base.values(),*extra.values()]),dtype=np.float32,order='C')
    assert len(set(cols))==len(cols) and np.isfinite(mat).all()
    return mat,cols,len(base)
