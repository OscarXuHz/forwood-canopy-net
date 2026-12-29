"""瑞典单树三维法截面追踪。输入只有本树 XYZ，长度为米。"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import ndtr
from scipy.ndimage import gaussian_filter1d,maximum_filter1d
from math import cos,sin,atan2,hypot,sqrt

def unit(v):
    return v/max(1.e-12,np.linalg.norm(v))

def trace(kd,base,radial,guide,start):
    # 顺着枝向每 3.5 cm 更新中心。法截面宽度只描述可见部分。
    v=unit(guide);step=.035
    origin=base+v*min(.158,max(.032,start)/max(.36,v@radial))
    center=origin.copy()
    history=[];miss=0;travel=0.
    for j in range(41):
        if np.linalg.norm(center-base)>1.42 or (v@radial)<.24:break
        span=.027+min(.009,j*.001)+.006*miss
        ids=kd.query_ball_point(center,hypot(span,.020))
        ok=False
        if len(ids)>=2:
            off=kd.data[ids]-center
            ax=off@v
            norm=off-ax[:,None]*v
            dist2=np.einsum('ij,ij->i',norm,norm)
            live=(abs(ax)<.020)&(dist2<span*span)
            if np.count_nonzero(live)>=2:
                z=norm[live];x=ax[live];r2=dist2[live]
                # 限幅的二次重心修正，对远侧杂波降权。
                w=1/(1+r2/(.016**2))
                shift=(w@z)/w.sum()
                for _ in range(2):
                    r2=np.sum((z-shift)**2,axis=1)
                    w=1/(1+(r2/.00036)**2)
                    shift=(w@z)/(w.sum()+.50)
                # 在当前法平面内估算加权直径，细长散布只给较弱支持。
                q=z-shift
                cov=(q.T*w)@q/max(w.sum(),.01)
                sp=max(0.,np.trace(cov))
                di=2.*sqrt(sp)
                iso=sqrt(max(0.,4*(cov[0,0]*cov[1,1]+cov[1,1]*cov[2,2]+cov[0,0]*cov[2,2]-cov[0,1]**2-cov[1,2]**2-cov[0,2]**2)))/(sp+1.e-7)
                full=(np.ptp(x)>.009) or (len(z)>=5)
                ok=(w.sum()>1.20 and np.linalg.norm(shift)<.022+.004*miss and (full or len(history)<2 or miss==0))
        if not ok:
            miss+=1
            if miss>2:break
            center+=step*v
            continue
        cen=center+shift
        if history:
            tail=history[max(0,len(history)-3)][0]
            u=unit(cen-tail)
            if u@v<.62 or (cen-history[-1][0])@radial<-.004:break
            v=unit(.49*v+.51*u)
        travel=np.linalg.norm(cen-base)
        history.append((cen,travel,di,iso,min(1.,w.sum()/8.),float(full),j))
        miss=0
        center=cen+step*v
    if not history:return np.zeros(9)
    positions=np.stack([r[0] for r in history])
    distance,di,iso,rho,full,idx=np.array([r[1:] for r in history]).T
    inner=distance<=max(.20,distance[0]+.08)
    width=np.median(di[inner])
    coherence=1/(1+(np.median(np.abs(di[inner]-width))/.007)**2)
    taper=np.clip((width-np.median(di[-3:]))/.016,-1,1)
    # 线性回推只用前段实测中心，和近端现有根高按外推距离收缩。
    near=positions[inner]-base
    w=rho[inner]+.12
    dx=near@radial
    xm=w@dx/w.sum();ym=w@near[:,2]/w.sum()
    slope=(w*(dx-xm))@near[:,2]/(.00045+w@(dx-xm)**2)
    dz=np.clip(ym-xm*slope,-.045,.045) if len(near)>1 else 0.
    corrected=dz*min(1.,len(near)/4)*np.exp(-max(0.,dx[0]-.055)/.075)
    v0=positions[min(3,len(history)-1)]-base
    return np.array([width,travel,np.mean(iso[inner]),np.mean(rho[inner]),coherence,taper,
         len(history)/(1+idx[-1]),corrected,atan2(v0[1],v0[0])])

def collect(points):
    from .branches import geometry
    s,q,rad,surf,nodes,b,groups=geometry(points)
    n=len(q)
    # 把已有轨迹近端从圆柱坐标还原到米制坐标，估出初始三维方向。
    starts=np.flatnonzero(np.r_[True,np.diff(nodes[:,0])!=0])
    stops=np.r_[starts[1:],len(nodes)]
    out=[]
    kd=cKDTree(points,leafsize=24)
    for j in np.flatnonzero(b['keep']):
        r=b['root'][j]
        k=int(np.clip(round(r*100),0,n-1))
        a=b['angle'][j]
        radial=np.array([cos(a),sin(a),0.])
        u=nodes[starts[j]:stops[j]].astype(float)
        u=u[u[:,5]<max(.15,u[0,5]+.055)]
        h=np.rint(u[:,2]*100).astype(int).clip(0,n-1)
        X=np.column_stack((s[h,0]+u[:,4]*np.cos(u[:,3]),s[h,1]+u[:,4]*np.sin(u[:,3]),u[:,2]))
        rb=b['radius'][j]
        base=np.r_[s[k,:2],r]+radial*rb
        v=radial.copy();v[2]=b['slope'][j]
        # 融合横向偏转，根部回推保持局部，避免跨到另一枝。
        if len(u)>1:
            delta=X[-1]-X[0]
            if delta@radial>.016:v=unit(.45*unit(v)+.55*unit(delta))
        width,reach,iso,dense,coh,taper,occ,dz,heading=trace(kd,base,radial,v,b['entry'][j])
        if reach==0:continue
        angle=atan2(.65*sin(a)+.35*sin(heading),.65*cos(a)+.35*cos(heading))
        root=r+.68*dz
        quality=b['power'][j]**.70*(.5+.5*coh)*(.55+.45*dense)*(.65+.35*occ)
        out.append([root,angle,width,reach,quality,rb,iso,coh,taper,dense,occ,dz])
    return np.array(out,float).reshape(-1,12),n

def resolved(rows):
    # 同根且同向的轨迹保留质量和延伸共同最强的一条。
    if len(rows)==0:return rows
    root,theta,diam,L,p,r=rows[:,:6].T
    keep=np.zeros(len(rows),bool)
    for j in np.argsort(-p*(.5+np.minimum(.5,L)),kind='stable'):
        close=keep&(np.abs(root-root[j])<.056)
        sep=np.abs(np.sin(.5*(theta[close]-theta[j])))*2.
        if np.any(sep*(r[j]+.07)<np.maximum(.043,.6*(diam[j]+diam[close]))):continue
        keep[j]=True
    return rows[keep]

BASE=('directions','thick','far','joint','reach','diam','cross_section','taper','solid','dominant','second','third',
      'diam_second','reach_second','distinct_pair','balanced_pair','gap','coherent','angular_2','angular_3','isolated','scattered')
EXTRA=('joint','thick','far','second','distinct_pair','coherent','isolated')
NAMES=list(BASE)+[name+'/'+post for name in EXTRA for post in ('contrast','localmax','upper')]
def design(rows,n):
    rows=resolved(rows)
    raw=np.zeros((n,len(BASE)))
    if len(rows):
        roots,theta,width,L,quality,radius,iso,coh,taper,dense,occ,dz=rows.T
        # 用模糊的 ±5 cm 窗口近似高度不确定性。未见回波不计为实测零直径。
        for h in range(n):
            use=np.flatnonzero(np.abs(roots-h/100)<.10)
            if not len(use):continue
            diff=roots[use]-h/100
            p=quality[use]
            a=theta[use]
            d=np.clip(width[use]/.020,.0,1.9)
            l=np.clip(L[use]/.65,0.,1.8)
            w=p*(ndtr((.05-diff)/.017)-ndtr((-.05-diff)/.017))
            order=np.argsort(-w*(.4+l)*(.4+d),kind='stable')
            # 每个方向只贡献一枝，采用相对角避免固定方位边界。
            chosen=[]
            for j in order:
                if w[j]>.002 and all(cos(a[j]-a[k])<.92718385 for k in chosen):chosen.append(j)
            if not chosen:continue
            ix=np.array(chosen,dtype=int)
            u=w[ix];b=a[ix];x=d[ix];y=l[ix]
            g=use[ix]
            s=u*np.sqrt((.2+x)*(.15+y))
            rank=lambda v:np.pad(np.sort(v)[::-1],(0,3))[:3]
            first,second,third=rank(s)
            t=np.abs(np.sin(.5*(b[:,None]-b[None,:])))
            pair=np.triu(t*(s[:,None]*s[None,:]),1)
            match=np.exp(-.5*((x[:,None]-x[None,:])/.5)**2)
            close=np.exp(-.5*((diff[ix,None]-diff[ix][None,:])/.039)**2)
            total=s.sum()
            raw[h]=[np.sum(u/(u+.19)),u@(x>.82),u@(y>.74),total,u@y,u@x,u@(iso[g]*x*coh[g]),u@(taper[g]*x),
               u@(np.minimum(x,1.35)**2*np.minimum(y,1)),first,second,third,rank(u*x)[1],rank(u*y)[1],
               np.sqrt(pair.sum()),np.sqrt((pair*match).sum()),np.max(pair,initial=0.)**.5,np.sqrt((pair*close).sum()),
               abs(s@np.exp(2j*b)),abs(s@np.exp(3j*b)),first/(.17+total),max(0.,total-abs(s@np.exp(1j*b)))]
    # 与上下一段的可见枝条强弱作对照，位置只取本树未标注点云的相对高度。
    basis=np.arcsinh(raw)
    h=np.linspace(0,1,n)
    cols=[basis]
    for name in EXTRA:
        v=basis[:,BASE.index(name)]
        cols.append(np.column_stack((v-gaussian_filter1d(v,27,mode='nearest'),
                         v-maximum_filter1d(v,31,mode='nearest'),v*np.clip((h-.40)/.38,0.,1.))))
    a=np.column_stack(cols)
    assert a.shape==(n,len(NAMES)) and np.isfinite(a).all()
    return a

def from_xyz(points):
    rows,n=collect(points)
    return design(rows,n),rows
