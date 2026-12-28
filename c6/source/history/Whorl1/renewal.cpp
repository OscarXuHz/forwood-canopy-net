// Exact sum-product on ordered event sets; relative-height stratum at later mark.
// Empty sequence has mass 1. Tail K=1 enables linear-in-length finite corrections.
#include <vector>
#include <cmath>
#include <algorithm>
using std::vector;
static constexpr int D=160;
inline int band(int j,int n) {return std::min(3,(4*j)/std::max(1,n-1));}
extern "C" double infer(int n,const double* u,const double* K,double* m,
                         double* p,double* tail,int full) {
    vector<double> a(n),back(n),la(n),pot(n);
    double total=1.,shift=0.;
    for(int j=0;j<n;++j){
        if(total>1e80){
            for(int t=std::max(0,j-D);t<j;++t)a[t]/=total;
            shift+=std::log(total);
            total=1.;
        }
        const double* k=K+band(j,n)*D;
        double corr=0.;
        int dmax=std::min(D,j);
        #pragma omp simd reduction(+:corr)
        for(int t=0;t<dmax;++t)corr+=a[j-1-t]*(k[t]-1.);
        pot[j]=std::exp(u[j]);
        a[j]=(total+corr)*pot[j];
        la[j]=std::log(a[j])+shift;
        total+=a[j];
    }
    const double logZ=shift+std::log(total);
    total=1.;shift=0.;
    for(int j=n-1;j>=0;--j){
        if(total>1e80){
            for(int t=std::max(0,j-D);t<=j;++t)back[t]/=total;
            shift+=std::log(total);
            total=1.;
        }
        double s=total+back[j];
        m[j]=std::exp(la[j]+std::log(s)+shift-logZ);
        double b=pot[j]*s;
        total+=b;
        const double* k=K+band(j,n)*D;
        int dmax=std::min(D,j);
        #pragma omp simd
        for(int t=0;t<dmax;++t)back[j-1-t]+=b*(k[t]-1.);
    }
    if(std::abs(std::log(total)+shift-logZ)>1e-7)return -1.;
    if(full){
        // Condition on the first event in [lo,hi]. Subtract prefixes
        // with their most recent event in [lo,j) from each j's mass.
        vector<double> last(n+1,0.);
        for(int j=n-1;j>=0;--j)last[j]=last[j+1]+std::exp(la[j]-logZ);
        for(int i=0;i<n;++i){
            int lo=std::max(0,i-5),hi=std::min(n-1,i+5);
            tail[i]=last[lo];
            double s=0.;
            for(int j=lo;j<=hi;++j){
                const double* k=K+band(j,n)*D;
                double prev=0.;
                for(int t=lo;t<j;++t)prev+=std::exp(la[t]+u[j]-la[j])*k[j-1-t];
                s+=m[j]*(1.-prev);
            }
            p[i]=s;
        }
    }
    return logZ;
}
// Greedily assign each reference to the earliest remaining grid point in range.
// All calculations here in metres except integer grid offsets and spacing.
extern "C" void comb(int n,const double* ref,double* scores){
    int ix=0;
    constexpr double eps=1e-9;
    for(int step=8;step<=80;++step){
        int top=std::min(10000,(int)std::floor(100*(ref[n-1]+.05+eps)));
        for(int start=0;start<=1200;start+=5){
            int count=top<start?0:1+(top-start)/step;
            int cursor=0,hits=0;
            for(int j=0;j<n && cursor<count;++j){
                int at=(int)std::ceil((100*(ref[j]-.05-eps)-start)/step);
                cursor=std::max(cursor,at);
                if(cursor<count && start+cursor*step<=100*(ref[j]+.05+eps)){
                    ++hits;++cursor;
                }
            }
            scores[ix++]=2.*hits/(n+count);
        }
    }
}
