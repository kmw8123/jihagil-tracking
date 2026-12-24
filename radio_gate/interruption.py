"""Post hoc paired diagnosis. Schedule phase is used for scoring only."""
import numpy as np
from threadpoolctl import threadpool_limits
from . import fixed,model as m,evaluate as e,prepare,read,save,check,stamp
from .evaluate import ev,trees


def version():
    return e.version('dropout',True)|stamp('interruption.py locked-dropout.json locked-full.json locked-off.json')


def generate():
    bank=read('weights')
    rows=[]
    index=fixed.ready()
    for s,i,w in prepare.walks('common'):
        d=fixed.load(s,i,index)
        t=d['t']
        base=d['dropout_view']
        a=m.design(t,d['v'],base,w['target'],w['score'],d['dropout_pulse'])
        gain=trees.predict(bank['model'],a['x'])
        joint=m.blend(a,m.accept(a,gain,bank['threshold']))
        screens=dict(full=d['full_view'],off=d['off_view'],previous=base,always=a['screen'],joint=joint)
        rows.append((s,i,t,d['origin'],screens))
    check(index==fixed.ready() and len(rows)==63,'Stale dropout screen')
    return rows


def compare(data,mask):
    block={k:v[mask] for k,v in data.items()}
    out={}
    for r in (3,5):
        ok={k:(x[:,0]<=r)&(x[:,1]==1) for k,x in block.items()}
        clear,base,after=ok['full'],ok['previous'],ok['joint']
        # These are matched outcomes, not a counterfactual at a single tick.
        lost=clear&~base
        n=lambda v:int(v.sum())
        out[str(r)]=dict(counts={k:n(a) for k,a in ok.items()},
                         missed_after_masking=n(lost),gained_after_masking=n(base&~clear),
                         recovered=n(lost&after),recovered_other=n(~clear&~base&after),
                         disrupted=n(base&~after),same_floor_misses=n(~base&(block['previous'][:,1]==1)),
                         always_available=n(~base&ok['always']))
    return dict(references=int(mask.sum()),metrics=out)


def analyze(rows):
    paths={k:[] for k in rows[0][-1]}
    clock=[]
    for s,i,t,origin,outs in rows:
        y=ev.truth(s,i)
        j=t.searchsorted(y[1:,0],side='right')-1
        clock.extend(t[j]-(t[0]-.5))
        for k,a in outs.items():
            paths[k].append(ev.evaluate(t,a,y,origin))
    data={k:np.concatenate(a) for k,a in paths.items()}
    for k,path in data.items():
        mode=k if k in ('full','off') else 'dropout'
        arm='previous' if mode==k else k
        check(ev.tables(path)==read('locked-'+mode)['groups']['all']['scores'][arm],'Score drift')
    elapsed=np.array(clock)
    phase=elapsed%75.
    parts=dict(initial=elapsed<30.,resuming=(elapsed>=75.)&(phase<5.),
               receiving=(elapsed>=75.)&(phase>=5.)&(phase<30.),
               gap_first=(phase>=30.)&(phase<35.),gap_mid=(phase>=35.)&(phase<50.),gap_late=phase>=50.)
    check(np.all(sum(x.astype(int) for x in parts.values())==1),'Missing clock windows')
    groups=dict(all=elapsed>=0.,permitted=phase<30.,blocked=phase>=30.,**parts)
    return {k:compare(data,b) for k,b in groups.items()}


def main():
    src=version()
    groups=analyze(generate())
    check(src==version(),'Control changed')
    save('interruption',dict(source=src,groups=groups))
    for k,d in groups.items():
        print(k,d['references'],d['metrics']['5'],flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
