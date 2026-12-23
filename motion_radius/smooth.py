"""Damp corrections separately from motion. All parameters shared by both sensor modes."""
from collections import defaultdict,Counter
import sys
import numpy as np
from threadpoolctl import threadpool_limits
from route_transfer.online import cap,dot
from uah_trial.verify import check
from . import evaluate as e,learn,SITES,MODES,source,read,save

c=e.c
ev=e.ev


class Filter:
    def __init__(self):
        self.screen=None
        self.last_step=self.offset=0j
        self.level=None

    def tick(self,base,target,floor,motion):
        if not np.isfinite([base,target,motion,floor]).all():
            raise ValueError('Cannot move to a nonfinite point')
        if self.screen is None:
            self.screen=base
        if self.level!=floor:
            self.level=floor
            self.offset=self.last_step=0j
        self.offset+=.40*(target-base-self.offset)
        diff=base+self.offset-self.screen
        # Keep most of the commanded inertial move when the previous estimate was delayed.
        if abs(motion)>.1:
            axis=motion/abs(motion)
            diff-=.65*min(0.,dot(diff,axis))*axis
        back=dot(diff,self.last_step)<-.5*abs(diff)*abs(self.last_step)
        if back and (abs(motion)<.10 or dot(diff,motion)<.5*abs(diff)*abs(motion)):
            diff=.35*diff+.30*self.last_step
        self.last_step=cap(diff,1.5)
        self.screen+=self.last_step
        return self.screen


def emit(b,g,v):
    if len(v)!=len(b) or not np.array_equal(b[:,2],g[:,2]):
        raise ValueError('Changed floors or times')
    out=b.copy()
    state=Filter()
    for j,(p,q,s) in enumerate(zip(b,g,v,strict=True)):
        z=state.tick(complex(*p[:2]),complex(*q[:2]),p[2],s)
        out[j,:2]=z.real,z.imag
    return out


def provenance(mode):
    return e.provenance(mode)|source('SMOOTH.md smooth.py results-'+mode+'.json')


def main(mode):
    check(mode in MODES,'Unknown mode')
    src=provenance(mode)
    original=read('results-'+mode)
    check(original['source']==e.provenance(mode),'Changed predictors')
    files=c.infer.frozen()
    prepared=c.p.ready()
    records=defaultdict(list)
    stats=Counter()
    groups={}
    routes=[]
    checked=0
    for site in SITES:
        net=learn.load(site,mode)
        if mode=='research':
            rows=c.p.train(site,prepared)
            keys=c.levels.h.channels(rows)
            bank=c.levels.h.join([c.levels.h.marker(w,keys) for w in rows])
        else:
            keys=bank=None
        for i in range(c.infer.rec.N[site]):
            a,views,_=e.replay(mode,site,i,files,prepared,net,keys,bank)
            ref,guard=views['prior'],views['guarded']
            new=emit(ref,guard,a['v'])
            n=len(new)//2
            np.testing.assert_array_equal(new[:n],emit(ref[:n],guard[:n],a['v'][:n]))
            checked+=1
            stats.update(ev.motion(ref,new))
            y=ev.truth(site,i)
            for k,v in [('prior',ref),('guarded',guard),('filtered',new)]:
                records[k].append(ev.evaluate(a['t'],v,y,a['origin']))
            order=ev.points(y)
            routes.extend([groups.setdefault((site,min(order,order[::-1])),len(groups))]*(len(y)-1))
        print(mode,site,checked,flush=True)
    combined={k:np.vstack(v) for k,v in records.items()}
    values=combined['filtered']
    diffs={}
    for k in ('prior','guarded'):
        check(ev.tables(combined[k])==original['values'][k]['scores'],'Prior changed')
        diffs[k]=ev.paired(combined[k],values,np.array(routes))
    check(src==provenance(mode) and len(groups)==25 and len(routes)==691 and checked==63,'Changed inputs')
    totals=ev.tables(values)
    print(mode,totals,diffs['guarded'],stats,flush=True)
    save('smooth-'+mode,dict(source=src,checks=checked,stats=stats,scores=totals,paired=diffs))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
