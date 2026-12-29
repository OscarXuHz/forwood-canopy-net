// Robust stem axis from the point cloud alone. Heights and distances in m.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <random>
#include <array>
#include <numeric>
#include <limits>
using namespace std;
namespace {
constexpr double TAU=6.283185307179586;
struct XY {double x,y;};
struct Fit {double x,y,r;};
double sq(double x){return x*x;}
int sector(double x,double y,int n) {return int((atan2(y,x)/TAU+.5)*n)%n;}
void solve(double A[3][4],double* delta){
    for(int j=0;j<3;++j){
        double d=A[j][j]; if(d<=1e-12)return;
        for(int k=j;k<4;++k) A[j][k]/=d;
        for(int i=0;i<3;++i) if(i!=j){
            double v=A[i][j]; for(int k=j;k<4;++k)A[i][k]-=v*A[j][k];
        }
    }
    for(int j=0;j<3;++j)delta[j]=A[j][3];
}
bool circle(XY a,XY b,XY c,Fit&f){
    double x=b.x-a.x,y=b.y-a.y,u=c.x-a.x,v=c.y-a.y;
    double d=2*(x*v-y*u); if(abs(d)<.00012)return false;
    double s=(x*x+y*y),t=(u*u+v*v);
    double i=(v*s-y*t)/d,j=(x*t-u*s)/d;
    f={a.x+i,a.y+j,sqrt(i*i+j*j)};
    return f.r>.009 && f.r<.415;
}
Fit base(const vector<XY>&pts){
    // Densest 30 cm neighbourhood. Also works for a partial, one-sided arc.
    Fit o={0.,0.,.12}; if(pts.empty())return o;
    double best=0;
    for(size_t i=0;i<pts.size();i+=pts.size()/240+1){
        XY a=pts[i]; double sx=0,sy=0,w=0;
        for(size_t j=0;j<pts.size();j+=pts.size()/1800+1){
            XY b=pts[j];
            double k=max(0.,1-(sq(b.x-a.x)+sq(b.y-a.y))/.16);
            w+=k;sx+=b.x*k;sy+=b.y*k;
        }
        if(w>best)best=w,o={sx/w,sy/w,.12};
    }
    return o;
}
// Reward occupied sectors on an annulus. Saturate repeated returns in a sector.
double hit(const vector<XY>&p,Fit v,double tol,double*coverage=nullptr){
    double hist[36]={},n=0;
    double lo=sq(max(0.,v.r-tol*2)),hi=sq(v.r+tol*2);
    for(auto a:p){
        double x=a.x-v.x,y=a.y-v.y,d=x*x+y*y;
        if(d>hi || d<lo)continue;
        double residual=(sqrt(d)-v.r)/tol;
        double w=1./(1.+sq(residual)*2.);
        n+=w;hist[sector(x,y,36)]+=w;
    }
    double cap=clamp(p.size()/290.,1.,5.);
    double s=0;for(double a:hist)s+=min(1.,a/cap);
    if(coverage)*coverage=s/36.;
    return s+5.*sqrt(n/max<size_t>(1,p.size()));
}
Fit refine(const vector<XY>&p,Fit v,Fit prior,double reg,double tol,int niter){
    for(int it=0;it<niter;++it){
        double scale=tol*(1.+1.7*(1-it/double(niter)));
        double A[3][4]={},mass=0;
        double counts[36]={};
        for(auto a:p){
            double x=a.x-v.x,y=a.y-v.y,rr=x*x+y*y;
            if(rr<1e-8||abs(rr-v.r*v.r)>3*scale*(2*v.r+3*scale))continue;
            double r=sqrt(rr),e=r-v.r;
            if(abs(e)>3*scale)continue;
            double w=1./sq(1.+sq(e/scale));
            int j=sector(x,y,36);counts[j]+=w;
            w/=sqrt(1.+counts[j]*.08);
            double u[]={x/r,y/r,1.,e}; mass+=w;
            for(int k=0;k<3;++k)for(int l=0;l<4;++l)A[k][l]+=w*u[k]*u[l];
        }
        if(mass<2.)break;
        double b[]={prior.x-v.x,prior.y-v.y,prior.r-v.r};
        for(int i=0;i<3;++i){
            double t=.0001+(i==2?2.5:1.)*(reg*mass+min(2.,reg*18.));
            A[i][i]+=t; A[i][3]+=t*b[i];
        }
        double d[3]={};solve(A,d);
        v.x+=clamp(d[0],-.025,.025);v.y+=clamp(d[1],-.025,.025);
        v.r=clamp(v.r+clamp(d[2],-.02,.02),.006,.415);
    }
    return v;
}
Fit observe(const vector<XY>&all,Fit prior,double uncert,int mode,mt19937&rand,double& q){
    bool init=(mode==0);
    vector<XY> p; double cap=prior.r+(init?.48:.09+min(.40,uncert));
    for(auto a:all)if(sq(a.x-prior.x)+sq(a.y-prior.y)<cap*cap)p.push_back(a);
    if(p.size()<5){q=0;return prior;}
    if(p.size()>1600){
        for(int j=0;j<1600;++j)swap(p[j],p[j+rand()%(p.size()-j)]);
        p.resize(1600);
    }
    double tol=clamp(.0045+.04*prior.r,.005,.014);
    double xyerr=.025+uncert,rerr=.010+uncert*.16;
    auto score=[&](Fit v){
        double dist=(sq(v.x-prior.x)+sq(v.y-prior.y))/sq(xyerr);
        double dr=sq((v.r-prior.r)/rerr);
        if(!init&&(dist>13||dr>12))return -1.;
        if(init&&(v.r<.029 || v.r>.36 || dist>2.0))return -1.;
        double val=hit(p,v,tol);
        return init ? val/(1.+.07*dist+.015*dr) : val/(1.+.11*dist+.17*dr);
    };
    Fit best=prior;
    double s=score(prior);
    auto test=[&](Fit f){
        double d=score(f);
        if(d>s){s=d;best=f;}
    };
    test(refine(p,prior,prior,.02,tol,5));
    int limit=init?500:mode==2?5:(s>19?5:(s>9?22:68));
    for(int i=0;i<limit;++i){
        XY a=p[rand()%p.size()],b=p[rand()%p.size()],c=p[rand()%p.size()];
        Fit f; if(circle(a,b,c,f))test(f);
        if(init)continue;
        double x=a.x-b.x,y=a.y-b.y,d=x*x+y*y;
        if(d<.00008 || d>4.*sq(prior.r))continue;
        double t=sqrt(sq(prior.r)/d-.25);
        for(double k:{t,-t})
            test({.5*(a.x+b.x)-y*k,.5*(a.y+b.y)+x*k,prior.r});
    }
    Fit f=refine(p,best,prior,init?.0001:.013,tol*.85,7);
    if(!init && score(f)<s*.72)f=best;
    double cov;hit(p,f,tol,&cov);
    q=cov*min(1.,p.size()/55.);
    if(!init && q<.055)f=prior;
    return f;
}
}
extern "C" void spine(int n,const double* pts,int m,double* out,const double* guide){
    mt19937 rnd(122817);
    vector<vector<XY>> slices(m);
    for(int i=0;i<n;++i){
        auto p=pts+3*i;
        int a=max(0,int(ceil(p[2]*10-1.10))),b=min(m-1,int(floor(p[2]*10+1.10)));
        for(int j=a;j<=b;++j)slices[j].push_back({p[0],p[1]});
    }
    auto save=[&](int j,Fit f,double q){auto a=out+4*j;a[0]=f.x;a[1]=f.y;a[2]=f.r;a[3]=q;};
    if(guide){
        for(int j=0;j<m;++j){
            double q;auto a=guide+3*j;
            Fit f=observe(slices[j],{a[0],a[1],a[2]},.015,2,rnd,q);
            save(j,f,q);
        }
        return;
    }
    int at=0;double best=-1;Fit root={};
    for(int j:{9,13,17,21,25,30,36}){
        if(j>=m||slices[j].empty())continue;
        double q;auto f=observe(slices[j],base(slices[j]),.35,0,rnd,q);
        // Check persistence away from this slice.
        double score=q;
        for(int k:{j-4,j+4}){
            if(k>=0&&k<m){
                double qc;observe(slices[k],f,.025,2,rnd,qc);score+=qc*.4;
            }
        }
        if(score>best){best=score;root=f;at=j;}
    }
    save(at,root,max(0.,best/1.8));
    for(int dir:{1,-1}){
        Fit f=root;double vx=0,vy=0;int lost=0;
        double dr=clamp(root.r/max(50,m-at),.00024,.00135);
        double anchor=root.r*.75;
        for(int j=at+dir;j>=0&&j<m;j+=dir){
            double q=0;
            Fit pred={f.x+vx,f.y+vy,clamp(f.r-dir*dr,.007,.40)};
            double upper=.4,lower=.007;
            if(dir>0 && j==m*9/20)anchor=f.r;
            if(dir>0 && j>m*9/20){
                double taper=anchor*pow((m-j)/(.55*m),.72);
                upper=min(.4,1.23*taper+.005);lower=max(.007,.61*taper);
                pred.r=clamp(pred.r,lower,upper);
            }
            Fit obs=observe(slices[j],pred,.012+min(.32,lost*.011),1,rnd,q);
            obs.r=clamp(obs.r,lower,upper);
            double conf=clamp((q-.05)*3.6,.0,1.);
            double delta=clamp(.012+.003*lost,.012,.085);
            Fit cur={pred.x+conf*clamp(obs.x-pred.x,-delta,delta),
                     pred.y+conf*clamp(obs.y-pred.y,-delta,delta),
                     pred.r+conf*clamp(obs.r-pred.r,-.006,.006)};
            vx=clamp(.82*vx+.18*(cur.x-f.x),-.012,.012);
            vy=clamp(.82*vy+.18*(cur.y-f.y),-.012,.012);
            if(q<.15){++lost;vx*=.98;vy*=.98;}else lost=0;
            f=cur;save(j,obs,q);
        }
    }
}
