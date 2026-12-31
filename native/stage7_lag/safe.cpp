// A guarded factor update never drags the marker back to a stuck local cloud.
// Reuse the locked entry optimization and the graph movement primitive.
#include "lag.cpp"
API void guarded_lag(Lag* lag,int n,const double* data,const int* labels,int flags,Frame* o){
    Model &g=lag->g;
    vector<Sample> a(n);
    for(int t=0;t<n;t++){
        auto p=data+t*4;auto u=labels+t*5;
        a[t]={{float(p[0]),float(p[1])},{float(p[2]),float(p[3])},u[0],u[1],u[2],u[3],u[4]};
    }
    int live=a[0].guide,last=0,dep=0,arr=0;
    o[0]={live,live,-1,-1,0,0,0,0};
    for(int t=1;t<n;t++){
        auto &v=a[t];
        o[t]={live,live,-1,-1,0,t,0,0};
        if(v.dep>=0){dep=v.dep;arr=v.arr;}
        int gate=-1;
        if(g.level[live]!=v.desired){
            int pending=-1;
            int landed=lag->consider(a,o,t,dep,arr,last,pending);
            if(landed>=0&&pending>=0&&pending!=o[t].link){
                // Connectivity alone is not evidence for a distant wrong portal.
                auto alt=g.links[pending];
                float d0=(g.p[landed]-v.prior).len(),d1=(g.p[alt.b]-v.prior).len();
                if(d0>d1+24.f&&d0>35.f){
                    for(int i=t-o[t].window;i<t;i++)o[i].smoothed=o[i].id;
                    o[t]={live,live,-1,-1,0,t,0,0};landed=-1;
                }
            }
            if(landed>=0){live=landed;last=t;}
            else if(pending>=0)live=g.advance(live,g.links[pending].a,gate);
        }else{
            int goal=v.guide;
            if(g.level[goal]!=v.desired)goal=v.cloud;
            if(g.level[goal]!=v.desired)goal=live;
            float dist=(g.p[goal]-g.p[live]).len();
            int ref=goal;
            if((flags&1)&&dist<=2.15f&&v.step.sq()>.00001f){
                int lo=max(last,t-W);
                V x[W+1];lag->solve(a,o,lo,t,-1,x);
                V proposed=x[t-lo];
                V change=proposed-g.p[goal];
                float len=change.len();
                // Limit the gain when one positioning mode is inconsistent.
                V dest=g.p[goal]+change*(.76f/(1.f+len*len/16.f));
                float best=1e10f;
                for(auto u:g.around[live]){
                    float err=(g.p[u.b]-dest).sq()+.12f*(g.p[u.b]-g.p[live]-v.step).sq();
                    if(err<best){best=err;goal=u.b;}
                }
                if(best>1.f||(goal==live&&dist>1.f))goal=ref;
            }
            if(v.step.sq()>.00001f||g.level[v.guide]!=v.desired||dist>1.5f)
                live=g.advance(live,goal,gate);
        }
        o[t].gate=gate;
        o[t].id=o[t].smoothed=live;
    }
}
