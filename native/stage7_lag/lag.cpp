// Fixed-lag position factors over the Stage 6 graph. No label, route or destination inputs.
#include "../stage6_semantic/guard.cpp"
#include <deque>
#include <limits>
struct Sample {
    V step,prior;
    int cloud,guide,desired,dep,arr;
};
struct Frame {
    int id,smoothed,link,gate,correction,arrival,window,redo;
};
static_assert(sizeof(Frame)==8*sizeof(int));
constexpr int W=60;
struct Lag {
    Model &g;
    vector<vector<int>> rev;
    vector<vector<unsigned char>> hops;
    vector<int> index;
    vector<V> path;
    explicit Lag(Model* m):g(*m),rev(g.p.size()),index(g.p.size(),-1) {
        // min ticks to each registered entrance, including only legal, directed fare crossings
        for(int i=0;i<int(rev.size());++i)for(auto s:g.around[i])rev[s.b].push_back(i);
        for(auto l:g.links)if(l.type!=1&&index[l.a]<0) {
            index[l.a]=int(hops.size());
            hops.emplace_back(g.p.size(),255);
            auto& h=hops.back();h[l.a]=0;
            deque<int> q{l.a};
            while(!q.empty()){
                int i=q.front();q.pop_front();if(h[i]==W)continue;
                for(int k:rev[i])if(h[k]==255){h[k]=h[i]+1;q.push_back(k);}
            }
        }
    }
    // Continuous position chain with robust absolute factors, learned/filtered
    // relative displacements, and optional fixed entry. Solve both coordinates
    // simultaneously by elimination on a tridiagonal information matrix.
    void solve(const vector<Sample>& a,Frame *o,int lo,int hi,int goal,V* x){
        int n=hi-lo;
        x[0]=g.p[o[lo].id];
        if(n==0)return;
        V b[W+1];float diag[W+1],edge[W+1];
        for(int i=1;i<=n;i++)x[i]=x[i-1]+a[lo+i].step;
        if(goal>=0){
            V r=g.p[goal]-x[n];
            for(int i=1;i<=n;i++)x[i]=x[i]+r*(float(i)/n);
        }
        for(int pass=0;pass<3;pass++){
            diag[0]=1;b[0]=x[0];edge[0]=0;
            for(int i=1;i<=n;i++){
                int t=lo+i;const auto& v=a[t];
                V z=v.prior,cloud=g.p[v.cloud],display=g.p[v.guide];
                // Cauchy losses bound both global drift and erroneous local map modes.
                float q=.007f/(1+(z-x[i]).sq()/196.f);
                float u=g.level[v.cloud]==g.level[o[lo].id]?.022f/(1+(cloud-x[i]).sq()/49.f):0;
                float r=g.level[v.guide]==g.level[o[lo].id]?.006f/(1+(display-x[i]).sq()/144.f):0;
                diag[i]=q+u+r;
                b[i]=z*q+cloud*u+display*r;
                float w=1.f/(1.f+.85f*(x[i]-x[i-1]-v.step).sq());
                if(v.step.sq()<.0001f)w*=4.f;
                w=max(w,.20f);
                diag[i]+=w;b[i]=b[i]+v.step*w;
                if(i==1){edge[i]=0;b[i]=b[i]+x[0]*w;}
                else{edge[i]=-w;diag[i-1]+=w;b[i-1]=b[i-1]-v.step*w;}
            }
            if(goal>=0){diag[n]+=8000.f;b[n]=b[n]+g.p[goal]*8000.f;}
            for(int i=2;i<=n;i++){
                float r=edge[i]/diag[i-1];
                diag[i]-=r*edge[i];b[i]=b[i]-b[i-1]*r;
            }
            x[n]=b[n]*(1.f/diag[n]);
            for(int i=n-1;i>=1;i--)x[i]=(b[i]-x[i+1]*edge[i+1])*(1.f/diag[i]);
        }
    }
    // Discrete, endpoint-conditioned path in the trellis. Projection retains
    // enough ticks to still reach the facility through real edges and gates.
    float bridge(const vector<Sample>& a,Frame *o,int lo,int hi,int goal,int *nodes){
        auto &h=hops[index[goal]];
        int n=hi-lo,id=o[lo].id;
        if(h[id]>n)return 1e20f;
        V x[W+1];solve(a,o,lo,hi,goal,x);
        nodes[0]=id;
        float score=0.f;
        for(int i=1;i<=n;i++){
            float best=1e19f;
            int chosen=-1;
            for(auto v:g.around[id])if(h[v.b]<=n-i){
                float c=(g.p[v.b]-x[i]).sq()+.20f*(g.p[v.b]-g.p[id]-a[lo+i].step).sq();
                if(c<best){best=c;chosen=v.b;}
            }
            if(chosen<0)return 1e20f;
            score+=.36f*min(16.f,best)+.45f*(x[i]-x[i-1]-a[lo+i].step).sq();
            score+=.085f*min(64.f,(x[i]-a[lo+i].prior).sq()/16.f);
            nodes[i]=id=chosen;
        }
        return score;
    }
    // A confirmed change triggers an optimization over the accessible entrances.
    int consider(const vector<Sample>& a,Frame* o,int t,int dep,int arrival,int last,int &pending){
        int lo=max(last,t-W),start=o[lo].id,from=g.level[start],to=a[t].desired;
        int end=t-1;
        if(end<lo)return -1;
        int entry=clamp(dep,lo,end);
        V move={};
        for(int k=entry+1;k<=min(arrival,t);k++)move=move+a[k].step;
        float best=1e19f,minDist=1e19f;
        int target=-1,until=0;
        int chosen[W+1],trial[W+1];
        pending=-1;
        for(int j=0;j<int(g.links.size());j++){
            auto l=g.links[j];
            if(l.type==1||l.level!=from||l.to!=to)continue;
            float d=(g.p[l.a]-g.p[o[entry].id]).len();
            float assist=(g.p[l.a]-a[entry].prior).len();
            float odom=(g.p[l.b]-g.p[l.a]-move).len();
            if(l.type==4)odom=min(odom,1.5f+.4f*move.len());
            float prior=.65f*d+.65f*assist+2.75f*odom+.25f*(a[t].prior-g.p[l.b]).len();
            if(l.type==3&&move.len()>4.5f)prior+=10.f;
            if(prior<minDist){pending=j;minDist=prior;}
            int needed=hops[index[l.a]][start];
            int hi=max(entry,lo+needed);
            if(hi>end||prior>best)continue;
            float cost=prior+float(hi-entry)*.7f;
            cost+=bridge(a,o,lo,hi,l.a,trial)*.30f;
            if(cost<best){
                best=cost;target=j;until=hi;
                copy(trial,trial+hi-lo+1,chosen);
            }
        }
        if(target<0)return -1;
        auto link=g.links[target];
        o[t].window=t-lo;
        for(int k=lo+1;k<t;k++){
            int id=k>until?link.a:chosen[k-lo];
            if(id!=o[k].id)o[t].redo++;
            o[k].smoothed=id;
        }
        o[t].correction=1;
        o[t].link=target;o[t].arrival=max(lo,min(t,arrival));
        return link.b;
    }
    void infer(int n,const double* data,const int* labels,int flags,Frame* o) {
        vector<Sample> a(n);
        for(int t=0;t<n;t++){
            auto p=data+t*4;auto u=labels+t*5;
            a[t]={{float(p[0]),float(p[1])},{float(p[2]),float(p[3])},u[0],u[1],u[2],u[3],u[4]};
        }
        int live=a[0].guide,last=0,dep=0,arr=0;
        o[0]={live,live,-1,-1,0,0,0,0};
        for(int t=1;t<n;t++){
            o[t]={live,live,-1,-1,0,t,0,0};
            auto &v=a[t];
            if(v.dep>=0){dep=v.dep;arr=v.arr;}
            int gate=-1;
            if(g.level[live]!=v.desired){
                int pending=-1;
                int landed=consider(a,o,t,dep,arr,last,pending);
                if(landed>=0){live=landed;last=t;}
                else if(pending>=0)live=g.advance(live,g.links[pending].a,gate);
            }else{
                int goal=v.guide;
                if(g.level[goal]!=v.desired)goal=v.cloud;
                if(g.level[goal]!=v.desired)goal=live;
                if(flags&1) {
                    int lo=max(last,t-W);
                    V x[W+1];solve(a,o,lo,t,-1,x);
                    V dest=x[t-lo];
                    V ref=g.p[goal];
                    float err=(dest-ref).len();
                    float sep=(dest-g.p[live]).len();
                    bool anchor=g.level[v.cloud]==v.desired;
                    if(anchor && (g.p[v.cloud]-g.p[live]).len()<9.f && err>8.f)
                        goal=v.cloud;
                    if((sep<3.4f||err<6.f)&&v.step.sq()>.00001f) {
                        float best=1e19f;int found=live;
                        for(auto h:g.around[live]){
                            float cost=(g.p[h.b]-dest).sq()+.11f*(g.p[h.b]-g.p[live]-v.step).sq();
                            if(cost<best){best=cost;found=h.b;}
                        }
                        if(found!=live||sep<.8f)goal=found;
                    }
                }
                if(v.step.sq()>.00001f||g.level[v.guide]!=v.desired)
                    live=g.advance(live,goal,gate);
            }
            o[t].gate=gate;
            o[t].id=o[t].smoothed=live;
        }
    }
};
API Lag* allocate_lag(Model *m){return new Lag(m);}
API void optimize(Lag* l,int n,const double* data,const int* labels,int flags,Frame *out){l->infer(n,data,labels,flags,out);}
API void release_lag(Lag* l){delete l;}
