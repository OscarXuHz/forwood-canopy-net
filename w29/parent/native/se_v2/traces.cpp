// Radial shells and ordered, one-to-one continuation of individual shoots.
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstdint>
#include <array>
#include <tuple>
using namespace std;
namespace {
constexpr double PI=3.141592653589793,TAU=2*PI;
constexpr int A=48,B=25;
constexpr int K=12;
constexpr double E[K+1]={.006,.012,.020,.032,.048,.070,.100,.140,.195,.270,.370,.510,.690};
inline double sq(double x){return x*x;}
inline double delta(double a,double b){double d=a-b;return d>PI?d-TAU:(d< -PI?d+TAU:d);}
struct Point {float z,angle,r,d;};
struct Cell {float z=0,ang=0,r=0,d=0,z2=0;int mass=0;};
struct Node {
    double z=0,ang=0,r=0,d=0,sdz=0,sda=0;
    int mass=0,cells=0,k=0,prev=-1,next=-1,index=0;
};
struct Edge {
    double cost;
    int a,b;
    bool operator<(const Edge&other)const{return tie(cost,a,b)<tie(other.cost,other.a,other.b);}
};
// Circular, anisotropic connected components in height and azimuth.
void shell(vector<Node>&nodes,const vector<Point>&pts,int k,int m,double rb){
    double width=min(.013,.0055+.013*E[k]);
    int n=clamp(int(round(TAU*(rb+.5*(E[k]+E[k+1]))/width)),42,456);
    int rows=int((.01*m+.20)/width)+2;
    vector<Cell> grid(n*rows);
    vector<int> occ,todo;
    for(auto p:pts){
        int i=int((p.z+.10)/width);
        int j=int((p.angle+PI)*n/TAU);
        if(i<0||i>=rows)continue;
        int l=i*n+(j+n)%n;
        auto&c=grid[l];if(!c.mass)occ.push_back(l);
        c.mass++; c.z+=p.z;c.ang+=p.angle;c.r+=p.r;c.d+=p.d;
    }
    for(int l:occ){
        if(grid[l].mass<=0)continue;
        todo.clear();todo.push_back(l);grid[l].mass*=-1;
        for(size_t v=0;v<todo.size();++v){
            int h=todo[v]/n,a=todo[v]%n;
            for(int i=max(0,h-1);i<=min(rows-1,h+1);++i)for(int j=-1;j<=1;++j){
                int u=i*n+(a+j+n)%n;
                if(grid[u].mass>0){todo.push_back(u);grid[u].mass*=-1;}
            }
        }
        // Penalise sheet-like returns. Do not route through a merged slab.
        if(todo.size()>520)continue;
        Node f;f.k=k;f.cells=todo.size();
        double w=0,z0=0,v0=0,base=-grid[l].ang/grid[l].mass;
        for(int i:todo){
            auto&c=grid[i];int mass=-c.mass;
            double z=c.z/mass,v=delta(c.ang/mass,base),u=sqrt(min(mass,9));
            f.mass+=mass;w+=u;f.z+=u*z;f.ang+=u*v;f.r+=u*c.r/mass;
            f.d+=u*c.d/mass;z0+=u*z*z;v0+=u*v*v;
        }
        f.z/=w;f.r/=w;f.d/=w;f.ang/=w;
        f.sdz=sqrt(max(0.,z0/w-sq(f.z)));f.sda=f.r*sqrt(max(0.,v0/w-sq(f.ang)));
        f.ang=delta(f.ang+base,0.);
        if(f.sdz>.035+.16*E[k]||f.sda>.027+.10*E[k])continue;
        nodes.push_back(f);
    }
}
void connect(vector<Node>&v,const array<int,K+1>&end){
    for(int j=1;j<K;++j){
        vector<Edge> edges;
        for(int i=end[max(0,j-3)];i<end[j];++i){
            auto&a=v[i];if(a.next>=0 || (a.prev<0&&a.k>=8))continue;
            double vz=.12,vt=0;
            bool init=a.prev<0;
            if(!init){
                auto&p=v[a.prev];
                double dt=max(.007,a.d-p.d);
                vz=clamp((a.z-p.z)/dt,-1.8,2.25);vt=clamp(delta(a.ang,p.ang)*a.r/dt,-.95,.95);
            }
            double band=.052+(E[j+1]-a.d)*2.9;
            int first=lower_bound(v.begin()+end[j],v.begin()+end[j+1],a.z-band,
                                   [](const Node&x,double z){return x.z<z;})-v.begin();
            for(int b=first;b<end[j+1]&&v[b].z<=a.z+band;++b){
                auto&c=v[b];double dt=max(.004,c.d-a.d);
                double t=delta(c.ang,a.ang)*.5*(a.r+c.r),dz=c.z-a.z;
                if(abs(t)>.031+dt*1.14||abs(dz)>.047+dt*2.65)continue;
                double st=.006+.60*(a.sda+c.sda)+dt*(init?.37:.31);
                double sz=.007+.53*(a.sdz+c.sdz)+dt*(init?.84:.52);
                double cost=sq((dz-vz*dt)/sz)+sq((t-vt*dt)/st);
                cost+=.77*(j-a.k-1)+.25*sq(t/(.004+dt*.65))+.04*abs(log((c.mass+.5)/(a.mass+.5)));
                if(a.prev>=0)cost-=.45;
                if(a.mass==1)cost+=.32;
                if(c.mass==1)cost+=.30;
                if(cost<4.4)edges.push_back({cost,i,b});
            }
        }
        sort(edges.begin(),edges.end());
        for(auto e:edges)if(v[e.a].next<0&&v[e.b].prev<0){
            v[e.a].next=e.b;v[e.b].prev=e.a;
        }
    }
}
}
extern "C" int project(int n,const double*pts,int m,const double*axis,float*out,float*hist){
    int t=0;
    for(int i=0;i<n;++i){
        auto p=pts+i*3;int h=clamp(int(round(p[2]*100)),0,m-1);
        auto a=axis+3*h;
        double x=p[0]-a[0],y=p[1]-a[1],r=sqrt(x*x+y*y),d=r-a[2];
        if(p[2]<-.10 || d>.85)continue;
        double ang=atan2(y,x);
        float*e=out+4*(t++);e[0]=p[2];e[1]=ang;e[2]=r;e[3]=d;
        int c=int((ang/TAU+.5)*A)%A;
        int z=int(round(d/.003))+B/2;
        if(z>=0&&z<B)hist[((h/3)*A+c)*B+z]+=1;
    }
    return t;
}
extern "C" int trace(int n,const float*points,int m,const float*surface,float*polar,float*result,int limit,double rb){
    vector<Point> clouds[K];
    for(int i=0;i<n;++i){
        auto p=points+i*4;
        int h=clamp(int(round(p[0]*100)),0,m-1);
        double az=(p[1]/TAU+.5)*A;
        int a=(int(floor(az))+A)%A;
        int b=(int(floor(az-.5))+A)%A;double mix=az-.5-floor(az-.5);
        double offset=(1.-mix)*surface[h*A+b]+mix*surface[h*A+(b+1)%A];
        double d=p[3]-offset;
        auto v=polar+(h*A+a)*10;
        if(d<-.023)v[0]++;
        else if(d<-.008)v[1]++;
        else if(d<.003)v[2]++;
        else if(d<.006)v[3]++;
        else if(d<.012)v[4]++;
        else if(d<.024)v[5]++;
        else if(d<.055)v[6]++;
        else if(d<.13)v[7]++;
        else if(d<.31)v[8]++;
        else v[9]++;
        if(d>=E[0]&&d<E[K]){
            int k=upper_bound(E,E+K+1,d)-E-1;
            clouds[k].push_back({p[0],p[1],p[2],float(d)});
        }
    }
    vector<Node> nodes;
    array<int,K+1>end={};
    for(int k=0;k<K;++k){
        shell(nodes,clouds[k],k,m,rb);
        sort(nodes.begin()+end[k],nodes.end(),[](const Node&a,const Node&b){return a.z<b.z;});
        end[k+1]=nodes.size();
    }
    if((int)nodes.size()>limit)return -int(nodes.size());
    connect(nodes,end);
    int r=0,id=0;
    for(size_t i=0;i<nodes.size();++i){
        auto&head=nodes[i];if(head.prev>=0||head.k>=8)continue;
        if(head.next<0&&head.mass<2)continue;
        for(int j=i;j>=0;j=nodes[j].next){
            auto&node=nodes[j];auto u=result+10*(r++);
            u[0]=id;u[1]=node.k;u[2]=node.z;u[3]=node.ang;u[4]=node.r;u[5]=node.d;
            u[6]=node.sdz;u[7]=node.sda;u[8]=node.mass;u[9]=node.cells;
        }
        ++id;
    }
    return r;
}
