"""Label-free extraction for a single tree. Coordinates, radii and heights in metres."""
import io,ctypes as ct,math
from pathlib import Path
import laspy
import numpy as np
from scipy.ndimage import gaussian_filter1d,uniform_filter,median_filter
from scipy.linalg import solveh_banded
from .._metrics import source

K=ct.CDLL(str(Path(__file__).with_name("rings.so"))).ring
Array=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
K.argtypes=[Array,ct.c_int]+[ct.c_double]*4+[ct.c_int,ct.c_uint,Array]
K.restype=None
def smooth(y,w,penalty):
    """Argmin sum w*(x-y)^2 + penalty*sum second differences^2."""
    n=len(w)
    p=np.broadcast_to(penalty,(n-2,))
    ab=np.zeros((3,n))
    ab[0]=w
    ab[0,:-2]+=p;ab[0,1:-1]+=4*p;ab[0,2:]+=p
    ab[1,:-2]-=2*p;ab[1,1:-1]-=2*p
    ab[2,:-2]=p
    return solveh_banded(ab,y*w,lower=True,check_finite=False)

def mode_center(xy):
    # Count occupied height-band points in a sliding 0.6 m square.
    lo=xy.min(0)
    ij=((xy-lo)/.04).astype('i')
    a,b=ij.max(0)+1
    if a*b>3000000:return np.median(xy,axis=0)
    h=np.bincount(ij[:,0]*b+ij[:,1],minlength=a*b).reshape(a,b).astype(float)
    f=uniform_filter(h,15,mode='constant')+.04*uniform_filter(h,9,mode='constant')
    c=lo+.04*(np.array(np.unravel_index(f.argmax(),f.shape))+.5)
    for r in [.40,.33]:
        m=np.sum((xy-c)**2,axis=1)<r*r
        if m.sum()>5:c=.3*c+.7*xy[m].mean(axis=0)
    return c

def shape(z,h):
    rel=np.clip((h-z)/(h-1.3),0,1.25)
    return rel**.70*(1+.10*np.exp(-np.maximum(z-.55,0)/.50)-.022-.035*np.sin(np.minimum(z/6,1)*np.pi/2)+.012)*(1-.22*np.exp(-rel/.11))

def naive(xy,c,h):
    a=xy-c
    a=a[np.sum(a*a,axis=1)<.36**2]
    if len(a)>7:
        u,v,w=np.linalg.lstsq(np.column_stack([2*a,np.ones(len(a))]),(a*a).sum(axis=1),rcond=None)[0]
        r=math.sqrt(max(0.,w+u*u+v*v))
        if .025<r<.40:return float(r)
    return float(np.clip(h*.005,.035,.25))

def extract(raw,tree):
    las=laspy.read(io.BytesIO(raw),laz_backend=laspy.LazBackend.Lazrs)
    xyz=las.xyz
    del las
    xyz=xyz[np.argsort(xyz[:,2],kind="stable")]
    x=xyz[:,:2];v=xyz[:,2]
    h=float(v[-1])
    assert h>2 and np.isfinite(xyz).all()
    src=source(tree);air=src=='NO'
    def band(z,half):
        i,j=v.searchsorted([z-half,z+half])
        return x[i:j],v[i:j]
    base,_=band(1.35,.80)
    if len(base)<15:base=band(1.8,1.8)[0]
    if len(base)<3:base=x[:max(3,len(x)//10)]
    c0=mode_center(base)
    rn=naive(band(1.3,.42 if air else .16)[0],c0,h)
    # Rows of the radial image. Move 1.2 to 1.3 so score positions are exact.
    z=np.round(np.arange(.6,h-.045,.2),1)
    z[3]=1.3
    z=np.r_[z,h];n=len(z)
    sh=shape(z,h)
    tol=.024 if air else .0105
    half=.77 if air else .205
    def points(zz,win,c,sl,lim):
        a,t=band(zz,win)
        a=(a-c)-(t-zz)[:,None]*sl
        return a[(a[:,0]**2+a[:,1]**2)<lim*lim]
    def fit(zz,win,c,sl,pr,xr,rr,trials,seed):
        xy=points(zz,win,c,sl,min(.60,pr+max(.10,3*xr,3*rr)))
        out=np.zeros(3)
        K(np.ascontiguousarray(xy),len(xy),pr,xr,rr,tol,trials,seed,out)
        dd=np.hypot(xy[:,0]-out[0],xy[:,1]-out[1])
        err=dd-out[2]
        ok=abs(err)<tol*1.55
        count=int(ok.sum())
        # Inlier purity in a neighborhood, coverage, angular imbalance, residual scale.
        purity=count/max(1,(dd<out[2]+max(.048,3*tol)).sum())
        if count>=3:
            arc=xy[ok]-out[:2]
            phase=np.arctan2(arc[:,1],arc[:,0])
            bins=np.bincount(((phase+np.pi)*(24/(2*np.pi))).astype(int)%24,minlength=24)
            occ=(bins>=(max(1,count//260))).mean()
            balance=1-np.linalg.norm(np.mean(arc/np.maximum(dd[ok,None],1e-6),0))
            dev=np.median(abs(err[ok]))
        else:occ=balance=0.;dev=tol
        q=(min(1.,count/(28 if air else 75))*min(1.,purity*1.35)*
           min(1.,occ*2.1)*min(1.,balance*3.6+.10)*min(1.,tol*.68/(dev+1e-5)))
        return c+out[:2],out[2],np.array([q,count,purity,occ,balance,dev])
    sl0=np.zeros(2)
    cb,rb,eb=fit(1.3,half*1.35,c0,sl0,np.clip(h*.0054,.045,.245),.135,.095,2300,122701)
    if eb[0]<.04 or not .028<rb<.36:
        cb,rb=c0,float(np.clip(.6*rn+.4*h*.005,.035,.32))
    # First pass follows the trunk up and down from breast height.
    cen=np.zeros((n,2));rad=np.zeros(n);ev=np.zeros((n,6))
    for seq in (range(3,n),range(2,-1,-1)):
        sl=sl0.copy();cp=cb;rp=rb;last=3;prev=[]
        for i in seq:
            pred=cp+sl*(z[i]-z[last])
            pr=max(.008,.88*(rp+rb*(sh[i]-sh[last]))+.12*rb*sh[i])
            xr=.036 if air else .026
            rr=max(.010 if not air else .018,pr*.155)
            cc,r,e=fit(z[i],half,pred,sl,pr,xr,rr,265 if air else 170,62159+i)
            weight=min(1.,e[0]*2.8+.035)*min(1.,.055/(np.linalg.norm(cc-pred)+1e-7))
            cp=pred+(cc-pred)*weight
            rp=pr+np.clip(r-pr,-.035,.035)*weight
            cen[i]=cp;rad[i]=r;ev[i]=e
            prev.append(cp)
            if len(prev)>3:
                lag=min(len(prev)-1,5)
                vel=(cp-prev[-lag-1])/(z[i]-z[i-lag*(1 if i>=3 else -1)])
                sl=.68*sl+.32*vel
                sl*=min(1.,.145/(np.linalg.norm(sl)+1e-9))*(.88+.12*weight)
            last=i
    q=ev[:,0]
    sm=np.stack([smooth(t,.025+q,5.) for t in cen.T],1)
    slope=np.clip(np.gradient(sm,z,axis=0),-.19,.19)
    lo=(z>=.9)&(z<=min(3.8,h*.36))&(q>.12)
    if lo.sum()>=3:rb=float(np.clip(np.median(rad[lo]/sh[lo]),.025,.36))
    pr=rb*sh
    med=median_filter(rad,7,mode='nearest')
    med=np.clip(med,pr*.55,np.minimum(pr*1.60+.005,pr+.070))
    # Refine in tilt-corrected neighborhoods. Transform shells into radial images.
    ax=np.zeros((n,2));rawr=np.zeros(n);evi=np.zeros_like(ev)
    for i in range(n):
        r0=max(.006,.83*med[i]+.17*pr[i])
        a,b,e=fit(z[i],.64 if air else .132,sm[i],slope[i],r0,
                 .020 if air else .012,.022 if air else .013,180 if air else 105,13579+i)
        rawr[i]=b;ax[i]=a;evi[i]=e
    q,cnt,purity,occ,bal,dev=evi.T
    low=(z>=1.)&(z<=min(4.,h*.34))&(q>.18)
    if low.sum()>=3:rb=float(np.clip(np.median(rawr[low]/sh[low]),.025,.36))
    pr=rb*sh
    # Suppress isolated structures. Penalize curvature of departures from taper.
    w=q*np.exp(-.5*((rawr-median_filter(rawr,7,mode='nearest'))/(.018 if air else .011))**2)
    w/=1+((rawr-pr)/(.016+.24*pr))**4
    w*=np.clip((h-z)/1.2,0,1)
    vv=w.copy()
    for _ in range(4):
        lam=vv+(.019 if air else .008)
        lam[-1]=15.
        offset=smooth((rawr-pr)*vv/lam,lam,
                      (480. if air else 90.)*np.clip((z[1:-1]-1.)/2,.035,1.))
        g=np.clip(pr+offset,.43*pr,np.minimum(pr*1.55+.005,pr+.070))
        vv=w/(1+((rawr-g)/(.021 if air else .010))**2)
    g[-1]=0.
    near=gaussian_filter1d(vv,6)
    axis=sm+(ax-sm)*np.minimum(q*1.4,1)[:,None]
    # Thin/broad radial-by-height images, plus azimuthal occupancy at each radius.
    img=[];counts=[];quant=[];crown=[]
    for i in range(n):
        row=[];nums=[];qs=[]
        for win in (.19,.72):
            xy=points(z[i],win,axis[i],slope[i],g[i]+.135)
            d=np.hypot(xy[:,0],xy[:,1])
            ix=np.floor((d-g[i])/.005+.5).astype(int)+16
            valid=(ix>=0)&(ix<33)
            j=ix[valid]
            phase=np.arctan2(xy[valid,1],xy[valid,0])
            bins=((phase+np.pi)*(24/(2*np.pi))).astype(int)%24
            mat=np.bincount(j*24+bins,minlength=33*24).reshape(33,24)
            marginal=mat.sum(1)
            row.extend([np.sqrt(marginal/(2+len(j)))*2.5,(mat>0).mean(1)*2])
            nums.extend([len(d),len(j),int((abs(d-g[i])<.02).sum())])
            qs.extend(np.quantile(d-g[i],[.05,.20,.50,.75]) if len(d)>4 else [0.]*4)
        img.append(row);counts.append(nums);quant.append(qs)
        a,_=band(z[i],.45)
        dist=np.hypot(a[:,0]-axis[i,0],a[:,1]-axis[i,1])
        crown.append([len(a),int((dist>.5).sum()),int((dist>1.0).sum()),int((dist>1.5).sum())])
    counts=np.array(counts);crown=np.array(crown);quant=np.array(quant)
    ones=np.ones(n)
    def stat(arr):
        return np.repeat(np.asarray(arr).reshape(1,-1),n,axis=0)
    meta=stat([src=='FI',air,src=='SE',(h-24)/7,(rb-.13)/.065,(rn-rb)/.04,
             (rb/h-.005)/.002, np.mean(q),np.mean(q[z<.4*h]),np.mean(q[z>=.7*h])])
    f=np.column_stack([meta,z/h,(h-z)/h,np.sqrt((h-z)/h),np.exp(-z),z/25,(h-z)/20,
              np.minimum(z,3)/3,np.exp(-(h-z)/3),pr/.15,g/.15,(g-pr)/.023,
              (g/rb-sh)/.16,(rawr-g)/.018,(med-g)/.018,(rad-g)/.018,q,purity,occ,bal,
              dev/.008,vv,near,np.log1p(cnt)/7,ev[:,0],ev[:,2:5],np.linalg.norm(slope,axis=1)/.085,
              np.linalg.norm(ax-sm,axis=1)/.02,np.log1p(counts)/8,np.log1p(crown)/9,
              quant/.04,counts[:,2]/(counts[:,0]+1),counts[:,5]/(counts[:,3]+1)])
    assert np.isfinite(f).all()
    return dict(z=z,h=np.array(h),g=g,N=np.maximum(0.,rn*(h-z)/(h-1.3)),raw=rawr,prior=pr,
                q=q,count=cnt,occ=occ,weight=vv,axis=axis,crown=crown,points=np.array(len(v)),
                img=np.array(img,dtype='f'),f=np.clip(f,-3.,3.).astype('f'))
