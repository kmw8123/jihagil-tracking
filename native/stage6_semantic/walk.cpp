// Topological filter. Metres, half-second ticks.
#include <cmath>
#include <algorithm>
#include <vector>
#include <queue>
#include <functional>
#include <cstdint>
using namespace std;
struct V{
 float x=0,y=0;
 V operator+(V b)const{return {x+b.x,y+b.y};}
 V operator-(V b)const{return {x-b.x,y-b.y};}
 V operator*(float k)const{return {x*k,y*k};}
 float dot(V b)const{return x*b.x+y*b.y;}
 float sq()const{return dot(*this);}
 float len()const{return sqrtf(sq());}
 V unit()const{return (*this)*(1.f/max(.0001f,len()));}
};
static float sat(float d2,float r2){return d2/(r2+d2);}
struct Stream{
 uint32_t s=1729;
 float u(){s^=(s<<13);s^=(s>>17);s^=(s<<5);return float(s>>8)*5.96046448e-8f;}
 float z(){return (u()+u()+u()-1.5f)*2.f;}
};
struct Arc{int b;float len;int gate;};
struct Particle{int id; V residual,slow,fast,bias; float weight,yaw,scale;};
struct Link{int a,b,type,level,to;V axis;};
struct Model{
 using Entry=pair<float,int>;
 vector<V> p;
 vector<int> level,comp;
 vector<vector<Arc>> adj,around;
 vector<Link> links;
 vector<int> nearby,parent,pg;
 vector<float> d,gate_d;
 vector<int> touched;
 void clearD(){for(int i:touched)d[i]=1e9f;touched.clear();}
 void setD(int k,float v,int a=-1,int gate=-1){
    if(d[k]>1e8f)touched.push_back(k);
    d[k]=v;parent[k]=a;pg[k]=gate;
 }
 Model(int n,const double* x,int e,const int* edges,int f,const int* facilities):
     p(n),level(n),comp(n),adj(n),around(n),nearby(n,-1),parent(n),pg(n),d(n,1e9f),gate_d(n,1e9f) {
    for(int i=0;i<n;i++){p[i]={float(x[4*i]),float(x[4*i+1])};level[i]=int(x[4*i+2]);comp[i]=int(x[4*i+3]);}
    for(int i=0;i<e;i++){
        int a=edges[2*i],b=edges[2*i+1];
        float len=(p[a]-p[b]).len();adj[a].push_back({b,len,-1});adj[b].push_back({a,len,-1});
    }
    priority_queue<Entry,vector<Entry>,greater<Entry>> q;
    for(int j=0;j<f;j++){
        auto t=facilities+5*j;
        int a=t[0],b=t[1],k=t[2];
        links.push_back({a,b,k,level[a],level[b],(p[b]-p[a]).unit()});
        if(k!=1||t[3]<0)continue;
        int i=t[3],h=t[4];
        adj[i].push_back({h,(p[h]-p[i]).len(),j});
        if(nearby[i]<0){nearby[i]=j;gate_d[i]=0;q.push({0.f,i});}
    }
    // Distances to gates only on the accessible side.
    while(!q.empty()){
        auto [v,i]=q.top();q.pop();if(v>gate_d[i])continue;
        for(auto a:adj[i])if(a.gate<0&&v+a.len<gate_d[a.b]&&v+a.len<14.f){
            nearby[a.b]=nearby[i];gate_d[a.b]=v+a.len;q.push({v+a.len,a.b});
        }
    }
    for(int k=0;k<n;k++){
        q.push({0.f,k});setD(k,0);
        while(!q.empty()){
            auto [v,i]=q.top();q.pop();if(v>d[i])continue;
            around[k].push_back({i,v,pg[i]});
            for(auto a:adj[i])if(v+a.len<d[a.b]&&v+a.len<=1.500001f){
                setD(a.b,v+a.len,i,a.gate>=0?a.gate:pg[i]);q.push({d[a.b],a.b});
            }
        }
        clearD();
    }
 }
 // Display follows a feasible path too. No teleport when the best hypothesis changes.
 int advance(int a,int b,int &gate){
    gate=-1;
    if(a==b)return a;
    for(auto v:around[a])if(v.b==b){gate=v.gate;return b;}
    priority_queue<Entry,vector<Entry>,greater<Entry>> q;
    q.push({0.f,a});setD(a,0);
    int chosen=a;
    while(!q.empty()){
        auto [score,i]=q.top();q.pop();
        if(i==b){
            chosen=b;
            while(d[chosen]>1.500001f)chosen=parent[chosen];
            for(int j=chosen;j!=a;j=parent[j])if(pg[j]>=0)gate=pg[j];
            break;
        }
        if(score>d[i]+(p[i]-p[b]).len()+1e-4f)continue;
        for(auto v:adj[i])if(d[i]+v.len<d[v.b]){
            setD(v.b,d[i]+v.len,i,v.gate);q.push({d[v.b]+(p[v.b]-p[b]).len(),v.b});
        }
    }
    clearD();return chosen;
 }
 int landing(int node,int floor,V delta,V prior,float &gap,bool strict){
    int winner=-1;float least=1e12f;gap=0;
    for(int j=0;j<int(links.size());j++){
        auto l=links[j]; if(l.type==1||l.level!=level[node]||l.to!=floor)continue;
        V span=p[l.b]-p[l.a];
        float start=(p[node]-p[l.a]).len(),motion=(span-delta).len();
        float cost=start+1.22f*motion+.26f*min((prior-p[l.b]).len(),50.f);
        if(comp[node]!=comp[l.a]){if(strict)continue;cost+=5.f;}
        if(l.type==3&&delta.len()>5.f)cost+=10.f;
        if(l.type==4)cost=min(cost,start+2.5f+.35f*delta.len()+.3f*(prior-p[l.b]).len());
        if(cost<least){least=cost;winner=j;gap=start;}
    }
    if(least>65.f)return -1;
    return winner;
 }
 void run(int n,int start,int flags,const double* data,int* out){
    const int N=80;
    Particle a[N],tmp[N];Stream r;
    bool adaptive=flags&1,portal=flags&2;
    auto init=[&](int start){
        for(auto &u:a)u={start,{},p[start],p[start],{},1.f/N,.23f*r.z(),.083f*r.z()};
    };
    init(start);
    int live=start,lastfix=0;
    for(int j=0;j<n;j++){
        const double* row=data+j*12;
        V step={float(row[0]),float(row[1])},prior={float(row[2]),float(row[3])};
        V fix={float(row[4]),float(row[5])};
        float acc=float(row[6]),trust=float(row[7]);
        int dep=int(row[8]),floor=int(row[9]);
        V vertical={float(row[10]),float(row[11])};
        int gate=-1,link=-1;float offset=0;
        if(dep>=0&&level[live]!=floor){
            int node=out[dep*5];
            if(level[node]!=level[live])node=live;
            link=landing(node,floor,vertical,prior,offset,flags&4);
            if(link>=0){live=links[link].b;init(live);}
        }
        float pace=step.len(),dt=.5f*(j-lastfix);
        float keep=acc>0?expf(-dt/50.f):1;
        V mean={};float sum=0,ss=0;
        if(link<0&&j>0){
            for(auto &u:a){
                int node=u.id;
                float cost=0;
                if(pace>.001f){
                    u.yaw=clamp(.976f*u.yaw+.061f*r.z(),-1.15f,1.15f);
                    u.scale=clamp(.957f*u.scale+.028f*r.z(),-.32f,.32f);
                    float si=sinf(u.yaw),co=cosf(u.yaw);
                    // Preserve forward progress lost by averaging a dispersed heading
                    // distribution. E cos(yaw) = exp(-variance/2) for a centred normal.
                    V delta=V{co*step.x-si*step.y,si*step.x+co*step.y}*((1.f+u.scale)*1.04f);
                    int h=nearby[node];
                    if(portal&&h>=0&&gate_d[node]<12.f){
                        auto l=links[h];V mid=(p[l.a]+p[l.b])*.5f;
                        V aim=mid+l.axis*.75f-p[node]-u.residual;
                        float alignment=l.axis.dot(step)/pace;
                        float before=aim.dot(l.axis);
                        if(alignment>.43f&&before>0&&aim.len()<before*1.6f+1.25f){
                            float g=clamp((12.f-gate_d[node])*.068f,.0f,.76f);
                            delta=delta*(1-g)+aim.unit()*(g*delta.len());
                        }
                    }
                    V dest=p[node]+u.residual+delta;
                    float least=1e6f;int best=node;
                    for(auto v:around[node]){
                        float err=(p[v.b]-dest).sq();
                        if(err<least){least=err;best=v.b;}
                    }
                    u.id=best;
                    V diff=dest-p[best];
                    float off=sqrtf(least);
                    u.residual=off>.41f?diff*(.41f/off):diff;
                    float blocked=max(0.f,off-.35f);
                    cost+=min(2.3f,blocked*blocked*6.f);
                    if(portal && comp[best]!=comp[node])cost-=.65f;
                }
                V pos=p[u.id]+u.residual;
                u.slow=u.slow*.977f+pos*.023f;
                u.fast=u.fast*.90f+pos*.10f;
                if(acc>0){
                    // Compare the current and delayed positions against the same radio observation.
                    float width=clamp(acc*.65f,4.f,26.f);
                    if(adaptive){
                        V pred=u.slow*.64f+u.fast*.36f;
                        V b=u.bias*keep;
                        V innov=fix-pred-b,now=fix-pos-b;
                        if(now.sq()<innov.sq()*.68f)innov=now;
                        float q=sat(innov.sq(),width*width);
                        cost+=2.55f*q+1.2f*sat((prior-pos).sq(),160.f);
                        u.bias=b+innov*(.46f*(1.f-q));
                    }else cost+=3.f*sat((prior-pos).sq(),150.f);
                    cost+=.9f*trust*sat((prior-pos).sq(),70.f);
                }
                u.weight*=expf(-cost);
                sum+=u.weight;mean=mean+pos*u.weight;ss+=u.weight*u.weight;
            }
            mean=mean*(1.f/sum);
            float best=1.e30f;int target=live;
            for(auto& u:a){
                u.weight/=sum;
                float x=(p[u.id]-mean).sq()+.06f*(p[u.id]-p[live]).sq()-.11f*min(3.f,u.weight*N);
                if(x<best){target=u.id;best=x;}
            }
            if(pace>.001f)live=advance(live,target,gate);
            if(sum*sum<.6f*N*ss){
                int k=0;float f=a[0].weight,z=r.u()/N;
                for(int i=0;i<N;i++,z+=1.f/N){
                    while(f<z&&k<N-1)f+=a[++k].weight;
                    tmp[i]=a[k];tmp[i].weight=1.f/N;
                }
                copy(tmp,tmp+N,a);
            }
        }
        if(acc>0)lastfix=j;
        out[j*5]=live;out[j*5+1]=gate;out[j*5+2]=link;
        out[j*5+3]=int(offset*100);out[j*5+4]=dep>=0&&level[live]!=floor;
    }
 }
};
#define API extern "C" __declspec(dllexport)
API Model* create(int n,const double* x,int e,const int* edges,int f,const int* links){
    return new Model(n,x,e,edges,f,links);
}
API void infer(Model* m,int n,int start,int flags,const double* data,int* out){
    m->run(n,start,flags,data,out);
}
API void release(Model* m){delete m;}
