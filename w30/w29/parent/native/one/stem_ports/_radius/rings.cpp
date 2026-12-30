// Deterministic soft-consensus circle search. Coordinates in m, recentered
// around the predicted axis. No labels, species or plot-specific tables.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <array>
using namespace std;
struct P {double x,y;};
struct Circle { double x,y,r; };
static inline double sq(double x){return x*x;}
static inline uint32_t rng(uint32_t &s){s^=s<<13;s^=s>>17;s^=s<<5;return s;}
static inline int sector(double x,double y){
    double t=abs(y)/(abs(x)+abs(y)+1e-12);
    int k=int(t*6);
    return (x>0? (y>0?k:23-k) : (y>0?11-k:12+k));
}
// A weak Gaussian prior is important when a scanner sees just the near arc.
extern "C" void ring(const double* xy,int n,double pr,double xr,double rr,
                     double tol,int trials,uint32_t seed,double* out){
    vector<P> sample;
    int m=min(n,600);
    if(m) for(int j=0;j<m;j++){
        int i=(n==m)?j:(j*n+int(rng(seed)%n))/m;
        sample.push_back(P{xy[2*i],xy[2*i+1]});
    }
    Circle c{0,0,pr};
    double best=-1;
    auto score=[&](Circle g){
        if(g.r<.004 || g.r>.46) return;
        double gap=(sq(g.x)+sq(g.y))/sq(xr)+sq((g.r-pr)/rr);
        if(gap>12.25) return;
        double mass=0,neg=0;
        uint32_t bits=0;
        double inner=sq(max(0.,g.r-2*tol)),outer=sq(g.r+2*tol);
        for(auto p:sample){
            double x=p.x-g.x,y=p.y-g.y,d=x*x+y*y;
            if(d>outer) continue;
            if(d<inner){neg++; continue;}
            double w=1./(1.+sq((sqrt(d)-g.r)/tol));
            mass+=w;
            if(w>.5)bits|=1u<<sector(x,y);
        }
        double span=__builtin_popcount(bits);
        double value=(mass-.17*neg)*(0.5+span/24.)/(1+.15*gap);
        if(value>best){best=value;c=g;}
    };
    score(c);
    for(int j=-6;j<=6;++j) score(Circle{0,0,pr+j*tol*.6});
    if(m>=3)for(int t=0;t<trials;t++){
        auto a=sample[rng(seed)%m], b=sample[rng(seed)%m], d=sample[rng(seed)%m];
        double u=b.x-a.x,v=b.y-a.y,s=d.x-a.x,f=d.y-a.y,det=2*(u*f-v*s);
        if(abs(det)<.00006)continue;
        double x=((u*u+v*v)*f-(s*s+f*f)*v)/det;
        double y=((s*s+f*f)*u-(u*u+v*v)*s)/det;
        score(Circle{a.x+x,a.y+y,sqrt(x*x+y*y)});
    }
    // Cauchy IRLS with weak center & radius constraint. First iterations
    // recover most of an arc, later iterations concentrate on the bark.
    for(int t=0;t<9 && m>3;t++){
        double sc=tol*(t<3?1.45:.84),A[3][4]={},ws=0;
        for(auto p:sample){
            double x=p.x-c.x,y=p.y-c.y,d=sqrt(x*x+y*y)+1e-10;
            double a[4]={x/d,y/d,1.,d-c.r};
            double w=1./sq(1.+sq(a[3]/sc));
            ws+=w;
            for(int i=0;i<3;i++)for(int j=0;j<=3;j++) A[i][j]+=w*a[i]*a[j];
        }
        double delta[3]={-c.x,-c.y,pr-c.r};
        double reg=max(1.0,ws*.022);
        for(int i=0;i<3;i++){
            double w=reg*sq(tol/(i==2?rr:xr));
            A[i][i]+=w;A[i][3]+=w*delta[i];
        }
        for(int i=0;i<3;i++){
            double div=A[i][i];
            for(int k=i;k<=3;k++)A[i][k]/=div;
            for(int j=0;j<3;j++)if(j!=i){
                double q=A[j][i];
                for(int k=i;k<=3;k++) A[j][k]-=A[i][k]*q;
            }
        }
        Circle g{c.x+A[0][3],c.y+A[1][3],c.r+A[2][3]};
        if(g.r<.004||g.r>.46||(sq(g.x)+sq(g.y))/sq(xr)+sq((g.r-pr)/rr)>12.25)break;
        c=g;
    }
    out[0]=c.x;out[1]=c.y;out[2]=c.r;
}
