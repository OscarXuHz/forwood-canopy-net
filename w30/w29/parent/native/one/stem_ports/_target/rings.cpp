// Deterministic cylinder proposals and sub-slab surface refinement. Metres.
#include <algorithm>
#include <array>
#include <vector>
#include <random>
#include <cmath>
#include <cstdint>
#include <numeric>
using namespace std;
constexpr int P=6, L=16;
struct Pt {double x,y,z,w;};
struct C {
    double x=0,y=0,r=0,dx=0,dy=0,dr=0;
    double score=0, fill=0, cov=0, vc=0, inside=0, out=0, sig=0, shape=0, n=0, purity=0;
};
static_assert(sizeof(C)==L*sizeof(double));
inline double sq(double x){return x*x;}
inline int angle(double x,double y,int n){
    return int((atan2(y,x)+M_PI)*(n/(2*M_PI)))%n;
}
bool solve(double A[P][P],double b[P]){
    for(int i=0;i<P;i++){
        if(A[i][i]<1e-8)return false;
        double v=1/A[i][i];
        for(int j=i;j<P;j++) A[i][j]*=v;
        b[i]*=v;
        for(int k=0;k<P;k++)if(k!=i){
            double t=A[k][i];
            for(int j=i;j<P;j++) A[k][j]-=t*A[i][j];
            b[k]-=t*b[i];
        }
    }
    return true;
}
inline double distance(const Pt& p, const C& a, double& x,double& y){
    x=p.x-a.x-p.z*a.dx; y=p.y-a.y-p.z*a.dy;
    return sqrt(x*x+y*y-sq(a.dx*x+a.dy*y)/(1+sq(a.dx)+sq(a.dy))+1e-14);
}
// A tilted tapered segment. Balance angular coverage and avoid singular arcs.
C fit(const vector<Pt>& pts,C a,double span,double noise,int loops,
      double reg,double regR,double regTilt,double regSlope,double balance){
    const C init=a;
    struct Item{double x,y,d,z,e,w;int j;};
    vector<Item> rows; rows.reserve(pts.size());
    for(int it=0;it<loops;it++){
        double scale=noise*(1+1.9*sq(1.-double(it)/max(1,loops-1)));
        double hist[32]={},tot=0;
        rows.clear();
        for(const Pt& p: pts){
            double x,y; double d=distance(p,a,x,y),e=d-a.r-a.dr*p.z;
            if(abs(e)>scale*3.5) continue;
            double w=p.w/sq(1+sq(e/scale));
            int j=angle(x,y,32);
            hist[j]+=w; tot+=w;rows.push_back({x/d,y/d,d,p.z,e,w,j});
        }
        if(rows.size()<6||tot<1) break;
        double A[P][P]={},b[P]={},tw=0;
        for(const Item& t:rows){
            double w=t.w*pow(tot/(hist[t.j]*32+tot*.22),balance);
            double g[]={t.x,t.y,1.,t.x*t.z,t.y*t.z,t.z};
            for(int i=0;i<P;i++){
                b[i]+=g[i]*w*t.e;
                for(int j=0;j<=i;j++)A[i][j]+=w*g[i]*g[j];
            }
            tw+=w;
        }
        double rr[]={reg,reg,regR,regTilt,regTilt,regSlope};
        double dev[]={init.x-a.x,init.y-a.y,init.r-a.r,init.dx-a.dx,init.dy-a.dy,init.dr-a.dr};
        for(int i=0;i<P;i++){
            for(int j=0;j<i;j++) A[j][i]=A[i][j];
            double prior=rr[i]*tw*(i>2?span*span:1.);
            A[i][i]+=prior; b[i]+=prior*dev[i];
        }
        if(!solve(A,b))break;
        double ratio=min(1.,1.2*scale/sqrt(1e-15+sq(b[0])+sq(b[1])+sq(b[2])));
        a.x+=b[0]*ratio; a.y+=b[1]*ratio; a.r=max(.005,a.r+b[2]*ratio);
        a.dx=clamp(a.dx+b[3]*ratio,-.16,.16); a.dy=clamp(a.dy+b[4]*ratio,-.16,.16);
        a.dr=clamp(a.dr+b[5]*ratio,-.045,.020);
    }
    return a;
}
void grade(const vector<Pt>& pts,C& a,double span,double tol,bool rough,bool sparse){
    uint64_t zocc=0,occ=0;
    double inside=0, outside=0, n=0, err=0, xx=0,yy=0,xy=0,sx=0,sy=0;
    double h[12]={};
    int zmask=0;
    for(const Pt& p:pts){
        double x=p.x-a.x-p.z*a.dx;
        double y=p.y-a.y-p.z*a.dy;
        double r=a.r+p.z*a.dr,ds=x*x+y*y;
        if(ds>sq(r+3*tol))continue;
        double d=sqrt(ds+1e-15),e=d-r;
        if(e<-tol){inside+=p.w;continue;}
        if(e>tol){outside+=p.w;continue;}
        int j=angle(x,y,12), u=clamp(int((p.z/span+1)*2.5),0,4);
        zmask|=1<<u; zocc|=1ull<<(12*u+j); occ|=1ull<<j;
        double w=p.w*(1-.55*sq(e/tol)); n+=w; h[j]+=w;
        err+=w*e*e; x/=d;y/=d;
        xx+=x*x*w; yy+=y*y*w; xy+=x*y*w; sx+=w*x;sy+=w*y;
    }
    double count=n;
    n+=1.e-7;xx=xx/n-sq(sx/n);yy=yy/n-sq(sy/n);xy=xy/n-sx*sy/(n*n);
    double sh=sqrt(max(0.,4*(xx*yy-xy*xy)));
    double fill=__builtin_popcountll(zocc)/60.,cv=__builtin_popcountll(occ)/12.,v=__builtin_popcount(zmask)/5.;
    double sat=0;
    for(double t:h)sat+=log(1+t);
    a.sig=sqrt(err/n); a.fill=fill; a.cov=cv; a.vc=v;a.shape=sh;
    a.n=count;a.inside=inside/n;a.out=outside/n;
    double purity=1/(1+inside/n*(sparse?1.7:3.)+.48*outside/n);
    a.purity=purity;
    double dens=min(1.,sat/(sparse?16.:23.));
    a.score=(.27*fill+.21*cv+.22*sh+.13*dens+.17*min(1.,log(1+count)/5.5))*
        (.28+.72*v)*pow(purity,sparse?.82:.64)*(.25+.75*min(1.,count/(sparse?15.:24.)))*
        (1.18-.6*a.sig/tol);
    if(rough) a.score*=1/(1+.4*sq(max(0.,a.r-.20)/.11));
}
bool near(C a,C b,double tol){
    return sq(a.x-b.x)+sq(a.y-b.y)+sq(a.r-b.r)<sq(tol);
}
extern "C" int propose(const Pt* input,int len,double z,double span,double H,int sparse,unsigned seed,C* result){
    if(len<10)return 0;
    mt19937 rand(seed);
    vector<Pt> pts;
    int n=min(len,7000);
    for(int i=0;i<n;i++){
        Pt p=input[(int64_t(i)*len+(len==n?0:rand()%len))/n];
        p.z-=z;
        pts.push_back(p);
    }
    double frac=clamp(1.-z/H,.03,1.);
    double approx=clamp(.0059*H*pow(frac,.60),.028,.26);
    double rmax=min(.415,approx*1.72+.074),rmin=clamp(approx*.28,.013,.055);
    double tol=sparse?.036:.012;
    int sn=min(n,670);
    vector<Pt> sm;
    for(int i=0;i<sn;i++)sm.push_back(pts[(i*n+(sn==n?0:rand()%n))/sn]);
    vector<C> cs;
    int trials=sparse?1450:920;
    for(int t=0;t<trials;t++){
        Pt p=sm[rand()%sn];
        double lim=2.15*min(rmax,approx*1.65+.03);
        auto next=[&](){
            Pt q;
            for(int k=0;k<30;k++){
                q=sm[rand()%sn];
                double d2=sq(q.x-p.x)+sq(q.y-p.y);
                if(d2<sq(lim)&&d2>sq(.4*rmin))break;
            }
            return q;
        };
        Pt q=next(),s=next();
        double x1=q.x-p.x,y1=q.y-p.y,x2=s.x-p.x,y2=s.y-p.y;
        double f=x1*x1+y1*y1,g=x2*x2+y2*y2,det=2*(x1*y2-x2*y1);
        if(abs(det)<.00008||det*det<.025*f*g)continue;
        double cx=(f*y2-g*y1)/det,cy=(g*x1-f*x2)/det;
        double r=sqrt(cx*cx+cy*cy);
        if(r<rmin||r>rmax)continue;
        C a={p.x+cx,p.y+cy,r,0,0,-.004};
        grade(sm,a,span,tol,true,sparse);
        a.score*=exp(-.12*sq(log(a.r/approx)));
        if(a.score>.006)cs.push_back(a);
    }
    sort(cs.begin(),cs.end(),[](C a,C b){return a.score>b.score;});
    vector<C> initial, out;
    for(auto c:cs){
        bool ok=true;
        for(auto p:initial)if(near(p,c,sparse?.049:.018)){ok=false;break;}
        if(!ok)continue;
        initial.push_back(c);
        if(initial.size()>=15)break;
    }
    for(auto c:initial){
        vector<Pt> sub;
        for(auto p:pts)if(sq(p.x-c.x)+sq(p.y-c.y)<sq(c.r+4*tol))sub.push_back(p);
        c=fit(sub,c,span,sparse?.032:.011,6,.005,.003,.022,.80,.62);
        if(c.r<rmin*.83||c.r>rmax)continue;
        grade(pts,c,span,sparse?.035:.012,false,sparse);
        c.score*=exp(-.15*sq(log(c.r/approx))-.035*(sq(c.dx)+sq(c.dy))/.0025);
        out.push_back(c);
    }
    sort(out.begin(),out.end(),[](C a,C b){return a.score>b.score;});
    int m=0;
    for(auto c:out){
        bool ok=true;
        for(int k=0;k<m;k++)if(near(result[k],c,sparse?.066:.033)){ok=false;break;}
        if(ok)result[m++]=c;
        if(m==9)break;
    }
    return m;
}
extern "C" void refine(const Pt* input,int len,double z,double span,int sparse,double noise,
                 double reg,double regR,double regTilt,double regSlope,double balance,C* init,C* result){
    vector<Pt> pts;
    double lim=init->r+noise*10+.12;
    for(int i=0;i<len;i++){
        Pt p=input[i];p.z-=z;
        if(sq(p.x-init->x)+sq(p.y-init->y)<sq(lim))pts.push_back(p);
    }
    *result=fit(pts,*init,span,noise,8,reg,regR,regTilt,regSlope,balance);
    grade(pts,*result,span,noise*1.34,false,sparse);
}
