// Follow-up layered graph display. Include the frozen kernel without changing its source.
#include "walk.cpp"
// raw[t, 7]: prior (x,y), filtered height, last stable level, net movement (x,y), pressure departure index.
// At a vertical transition the old floor is held until reaching the correct end of a real link.
#define ACCESS extern "C" __declspec(dllexport)
ACCESS void follow(Model* m,int n,const double* raw,const int* cloud,const int* guide,
       const int* island,const double* elev,int* out) {
    auto &p=m->p;auto &links=m->links;auto &level=m->level;
    int live=cloud[0],fail=0,desired=level[live],pending=-1;
    bool rescue=false;
    V displacement={};
    for(int j=0;j<n;j++){
        auto r=raw+7*j;
        V u={float(r[0]),float(r[1])};
        int gate=-1,link=-1,flag=0;
        int v=cloud[j],w=guide[j];
        if(int(r[3])!=desired) {
            desired=int(r[3]);pending=-1;
            displacement={float(r[4]),float(r[5])};
        }
        float diff=(p[v]-u).len();
        // Hysteresis: do not chase a single noisy absolute observation.
        if(!rescue){
            fail=diff>23.f?fail+1:0;
            if(fail>=8){rescue=true;fail=0;}
        }else{
            fail=diff<10.f?fail+1:0;
            if(fail>=4){rescue=false;fail=0;}
        }
        if(level[live]!=desired){
            // Resolve with reachable access from the displayed side. Never change
            // payment zone while riding. Allow a route through the gate to the lift.
            if(pending<0){
                float best=1e12f;
                for(int k=0;k<int(links.size());k++){
                    auto l=links[k];
                    if(l.type==1||l.level!=level[live]||l.to!=desired||island[live]!=island[l.a])continue;
                    float dist=(p[l.a]-p[live]).len();
                    float d=dist+.68f*(p[l.b]-u).len()+1.1f*(p[l.b]-p[l.a]-displacement).len();
                    if(level[v]==desired&&!rescue)d+=.5f*(p[v]-p[l.b]).len();
                    if(l.type==3&&displacement.len()>5.f)d+=8.f;
                    if(d<best){pending=k;best=d;}
                }
            }
            if(pending>=0){
                auto l=links[pending];
                if(live==l.a){
                    link=pending;live=l.b;pending=-1;
                }else{
                    live=m->advance(live,l.a,gate);flag|=4;
                }
            } else flag|=8;
        }else{
            int goal=v;
            // Intent to ride from barometric onset: steer towards a credible portal,
            // but a pass-by on level ground does not attract an estimated position.
            float dh=float(r[2]-elev[live]);
            if(fabsf(dh)>1.35f){
                int candidate=-1;float best=16.f;
                for(auto l:links)if(l.type!=1&&l.level==desired&&island[l.a]==island[live]&&
                    (elev[l.b]-elev[l.a])*dh>0){
                    float cost=(p[l.a]-p[live]).len()+.22f*(p[l.a]-u).len();
                    if(cost<best){best=cost;candidate=l.a;}
                }
                if(candidate>=0){goal=candidate;flag|=2;}
            }
            if(!(flag&2)&&(rescue||level[v]!=desired||island[v]!=island[live])&&level[w]==desired&&island[w]==island[live]){
                goal=w;flag|=1;
            }
            if(level[goal]==desired&&island[goal]==island[live]&&(r[6]>0||flag!=0))
                live=m->advance(live,goal,gate);
        }
        int* a=out+j*5;
        a[0]=live;a[1]=gate;a[2]=link;a[3]=flag;a[4]=(level[live]!=desired);
    }
}
