#include "../stage7_lag/safe.cpp"
// Read fixed, exported histogram trees without Python or pickle.
API void forest(int n,int dim,const float* x,int nt,const int* offset,const double* trees,
                double base,double* out){
    for(int i=0;i<n;i++){
        double v=base;
        for(int t=0;t<nt;t++){
            const double* src=trees+6*offset[t];
            const double* q=src;
            while(!int(q[5])){
                bool left=x[i*dim+int(q[0])]<=q[1];
                q=src+6*int(q[left?2:3]);
            }
            v+=q[4];
        }
        out[i]=v;
    }
}
// Bound the detour on foot, including directed fare barriers.
static int approach(Model &g,int a,int b,int &gate,float cap){
    gate=-1;
    if(a==b)return a;
    for(auto z:g.around[a])if(z.b==b){gate=z.gate;return b;}
    priority_queue<Model::Entry,vector<Model::Entry>,greater<Model::Entry>> q;
    q.push({0.f,a});g.setD(a,0);
    int ans=-1;
    while(!q.empty()){
        auto [cost,i]=q.top();q.pop();
        if(cost>cap)break;
        if(i==b){
            ans=i;
            while(g.d[ans]>1.500001f)ans=g.parent[ans];
            for(int j=ans;j!=a;j=g.parent[j])if(g.pg[j]>=0)gate=g.pg[j];
            break;
        }
        if(cost>g.d[i]+(g.p[i]-g.p[b]).len()+1e-4f)continue;
        for(auto e:g.adj[i]){
            float next=g.d[i]+e.len;
            if(next<g.d[e.b]){
                float h=next+(g.p[e.b]-g.p[b]).len();
                if(h>cap)continue;
                g.setD(e.b,next,i,e.gate);q.push({h,e.b});
            }
        }
    }
    g.clearD();
    return ans;
}
// b contains only sensors and the causal stage 7 output.
API void progress(Lag* lag,int n,const double* b,const int* aim,const double* elev,
                  int early,Frame* o){
    Model &g=lag->g;
    vector<Sample> a(n);
    for(int t=0;t<n;t++){
        auto r=b+t*20;
        a[t]={{float(r[0]),float(r[1])},{float(r[2]),float(r[3])},
            int(r[4]),int(r[5]),int(r[6]),int(r[7]),int(r[8])};
    }
    int live=int(b[9]),last=0,pending=-1,depart=0,notMoving=0,selected=-1;
    float bias=0;
    o[0]={live,live,-1,-1,0,0,0,0};
    for(int t=1;t<n;t++){
        auto r=b+t*20;
        int guide=int(r[9]),gate=-1,target=aim[t];
        auto &v=a[t];
        o[t]={live,live,-1,-1,0,t,0,0};
        if(int(r[10])>=0)pending=int(r[10]);
        if(g.level[guide]!=g.level[live]){
            const int lo=max(last,t-W),end=t-1;
            int k=pending;
            if(k<0||g.links[k].level!=g.level[live]||g.links[k].to!=g.level[guide]){
                float best=1.e9f;k=-1;
                for(int l=0;l<int(g.links.size());l++){
                    auto h=g.links[l];
                    if(h.type==1||h.level!=g.level[live]||h.to!=g.level[guide])continue;
                    float gap=(g.p[live]-g.p[h.a]).len()+(g.p[guide]-g.p[h.b]).len();
                    if(gap<best){best=gap;k=l;}
                }
            }
            if(k>=0){
                auto link=g.links[k];
                int steps=lag->hops[lag->index[link.a]][o[lo].id];
                if(steps<=end-lo){
                    int idx[W+1];
                    float w=lag->bridge(a,o,lo,end,link.a,idx);
                    if(w<1.e19f){
                        for(int u=lo+1;u<=end;u++){
                            o[u].smoothed=idx[u-lo];
                            if(o[u].smoothed!=o[u].id)o[t].redo++;
                        }
                        o[t].window=t-lo;o[t].link=k;o[t].correction=1;
                        if(v.arr>=0)o[t].arrival=max(lo,min(t,v.arr));
                        live=link.b;last=t;pending=-1;depart=t;selected=-1;notMoving=0;
                        bias=.5f*bias+.5f*float(r[19]-elev[live]);
                    }
                }
                if(o[t].link<0)live=g.advance(live,link.a,gate);
            }
        }else{
            pending=-1;
            float dh=float(r[19]-elev[live])-bias;
            bool climb=false;
            if(fabsf(dh)<.78f){
                bias+=.11f*dh;
                depart=t;selected=-1;
            }
            if(early && fabsf(dh)>1.02f && t-depart>=2){
                // An observed pressure change, not just proximity, enables early entry.
                float best=18.f;int candidate=-1;
                int entry=max(last,max(t-36,depart-2));
                V movement={};for(int j=entry+1;j<=t;j++)movement=movement+a[j].step;
                for(int k=0;k<int(g.links.size());k++){
                    auto h=g.links[k];
                    if(h.type==1||h.level!=g.level[live])continue;
                    float span=float(elev[h.b]-elev[h.a]);
                    if(dh*span<=0||fabsf(dh)>fabsf(span)+1.4f)continue;
                    int hops=lag->hops[lag->index[h.a]][live];
                    if(hops>18)continue;
                    V off=g.p[h.b]-g.p[h.a];
                    float frac=min(1.f,dh/span);
                    float err=(off*frac-movement).len();
                    if(h.type==4)err=min(err,1.5f+.4f*movement.len());
                    float c=.50f*(g.p[o[entry].id]-g.p[h.a]).len()+.26f*(g.p[guide]-g.p[h.a]).len()
                          +.30f*hops+1.20f*err+(h.type==3&&movement.len()>4.f?6.f:0.f)
                          -(k==selected?1.6f:0.f);
                    if(c<best){candidate=k;best=c;}
                }
                selected=candidate;
                if(candidate>=0){target=g.links[candidate].a;climb=true;}
            }
            notMoving=v.step.sq()<.00001f?notMoving+1:0;
            if(!climb && notMoving>1 && (g.p[live]-g.p[guide]).len()<10.f)target=live;
            int next=approach(g,live,target,gate,3.f+1.45f*(g.p[live]-g.p[target]).len());
            if(next<0)next=g.advance(live,guide,gate);
            live=next;
        }
        o[t].id=o[t].smoothed=live;
        o[t].gate=gate;
    }
}
