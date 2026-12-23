"""Compare following an immediate proposal with causal velocity correction."""
from collections import Counter,defaultdict
import sys
import numpy as np
from threadpoolctl import threadpool_limits
from route_transfer.online import cap,dot
from . import display,train,cache,evaluate,MODES,SITES,read,save,source,check

ev=evaluate.ev
METHODS=('limit','motion','combined')


def provenance(mode):
    return evaluate.provenance(mode)|source('follow.py FOLLOW.md results-'+mode+'.json')


def target(base,learned,support):
    # A remote proposal alone has limited influence. No averaging across competing corridors.
    if learned==base:
        return base+.43*cap(support-base,16.)
    if support!=base and abs(learned-support)<=3.:
        return .80*learned+.20*support
    return learned


class Follower:
    def __init__(self):
        self.shown=self.level=None
        self.move=0j

    def update(self,base,level,step,point,limit=False):
        if not np.isfinite([base,level,step,point]).all():
            raise ValueError('Invalid movement')
        if self.shown is None:
            self.shown=base
            self.level=level
            return base
        delta=point-self.shown
        if limit or self.level!=level:
            move=delta
        else:
            v=cap(step,1.5)
            error=delta-v
            # Correct persistent deviations quickly. Damp isolated changes near the target.
            gain=.42+.38*min(1.,abs(error)/4.)
            if point==base:
                gain=max(gain,.78)
            move=v+gain*error
            # Reject only unsupported reversals; a genuine U-turn follows the inertial step.
            if (dot(move,self.move)<-.50*abs(move)*abs(self.move)
                and (abs(v)<.10 or dot(v,move)<.45*abs(v)*abs(move))):
                move=.19*move+.36*self.move+.26*v
        self.move=cap(move,1.5)
        self.shown+=self.move
        self.level=level
        return self.shown


def emit(a,views,ranks,pool):
    b=a['base']
    out={k:b.copy() for k in METHODS}
    filters={k:Follower() for k in out}
    before=0
    for j,(x,y,f) in enumerate(b):
        base=complex(x,y)
        direct=complex(*views['direct'][j,:2])
        if j:
            before+=int(abs(direct-last)>1.50001)
        last=direct
        combined=target(base,direct,pool[j,ranks['support'][j]])
        for key,obj in filters.items():
            z=obj.update(base,f,a['v'][j],combined if key=='combined' else direct,key=='limit')
            out[key][j,:2]=z.real,z.imag
    return out,before


def main(mode):
    check(mode in MODES,'Unknown configuration')
    src=provenance(mode)
    ref=read('results-'+mode)
    check(ref['source']==evaluate.provenance(mode),'Changed parent')
    files=cache.ready(mode)
    models=train.load(mode)
    records=defaultdict(list)
    groups={}
    routes=[]
    masks=defaultdict(list)
    motion=defaultdict(Counter)
    walks=excess=0
    for site in SITES:
        for i in range(evaluate.c.infer.rec.N[site]):
            a=cache.load(site,i,mode,files)
            inputs={k:a[k] for k in ('base','v','z','q','t')}
            views,rank,pool=display.rerank(inputs,models)
            screens,count=emit(inputs,views,rank,pool)
            n=len(pool)//2
            cut={k:x[:n] for k,x in inputs.items()}
            short,_=emit(cut,{'direct':views['direct'][:n]},{'support':rank['support'][:n]},pool[:n])
            for k,x in screens.items():
                np.testing.assert_array_equal(short[k],x[:n])
                motion[k].update(ev.motion(a['base'],x))
            walks+=1
            excess+=count
            y=ev.truth(site,i)
            for key,screen in (views|screens).items():
                records[key].append(ev.evaluate(a['t'],screen,y,a['origin']))
            same=np.diff(y[:,3])==0
            masks['change'].append(~same)
            masks['multi'].append(np.full(len(same),not same.all()))
            masks['single'].append(np.full(len(same),same.all()))
            masks['negative'].append(y[1:,3]<0)
            masks['hand_protocol'].append(np.full(len(same),site in ('2018','2019')))
            for label in SITES:
                masks[label].append(np.full(len(same),label==site))
            order=ev.points(y)
            routes.extend([groups.setdefault((site,min(order,order[::-1])),len(groups))]*len(same))
        print(mode,site,walks,flush=True)
    values,_=evaluate.compare(records,masks,routes)
    check(all(values[k]==r for k,r in ref['values'].items()),'Reproduction failed')
    results={}
    for key in METHODS:
        r=values[key]
        r['versus']={k:ev.paired(np.vstack(records[k]),np.vstack(records[key]),np.array(routes))
                     for k in ('learned','direct','support')}
        results[key]=r
        print(mode,key,r['scores']['pass5'],r['scores']['pass3'],r['paired']['5'],motion[key],flush=True)
    check(walks==63 and len(groups)==25 and len(routes)==691 and cache.ready(mode)==files
          and src==provenance(mode),'Coverage or inputs changed')
    save('follow-'+mode,dict(source=src,mode=mode,checks=walks,routes=len(groups),stats=motion,
                             direct_excess=excess,values=results))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
