"""Replay both floor gates before opening any marker. Aggregate all 63 walks."""
from collections import Counter,defaultdict
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from . import landing as l,flight,arrival as a,cache,source,read,save,check,digest,SITES


def signature():
    return flight.signature()|a.provenance()|source('recheck.py flight-fit.json')


def load_engine():
    first=read('landing-fit')
    second=read('flight-fit')
    check(first['source']==l.provenance() and first['weights']==digest(l.WEIGHTS) and
          second['source']==flight.signature() and second['weights']==digest(flight.WEIGHTS),
          'Changed gate or input')
    model=joblib.load(l.WEIGHTS)
    prior=first['policies'][first['chosen']]
    risk=joblib.load(flight.WEIGHTS)
    cutoff=second['cuts'][second['chosen']]
    atlas=l.peaks.Atlas(l.learn.load(l.SITE,'phone'))
    inputs=l.learn.p.ready()
    edges=l.links(l.learn.p.train(l.SITE,inputs))
    # Also disclose the strongest eligible non-bypass policy selected on training folds.
    trials=second['scores']
    j=max(range(1,len(trials)),key=lambda j:flight.objective(trials[j],trials[0]))
    return inputs,(atlas,edges,model,prior,risk,cutoff,second['cuts'][j])


def predict(engine,o,w,inputs):
    d,first,p=a.forecast(o,w,inputs,*engine[:4])
    q=engine[4].predict_proba(d['x'])[:,1]
    level=flight.advance(d,p,q,engine[5])
    b=inputs['base']
    only=b.copy()
    only[:,2]=level
    check(np.all((level==b[:,2])|(level==first)),'New floor introduced')
    early=a.adjust(b,d,first)
    joint=a.adjust(b,d,level)
    a.ev.motion(only,joint)
    alt=flight.advance(d,p,q,engine[6])
    trial=a.adjust(b,d,alt)
    check(np.all((alt==b[:,2])|(alt==first)),'Unknown alternative')
    test=b.copy()
    test[:,2]=alt
    a.ev.motion(test,trial)
    return dict(prior=b,prior_joint=early,flight_level=only,flight_joint=joint,diagnostic=trial)


def movement(base,x,ix):
    change=x[:,2]!=base[:,2]
    delta=np.linalg.norm(x[:,:2]-base[:,:2],axis=1)>1.e-6
    return Counter(switches=int(np.count_nonzero(np.diff(x[:,2]))),
                   altered_ticks=int(change.sum()),moved_ticks=int(delta.sum()),
                   altered_marks=int(change[ix].sum()),moved_marks=int(delta[ix].sum()))


def main():
    src=signature()
    prepared,engine=load_engine()
    files=cache.ready('phone')
    records=defaultdict(list)
    stats=defaultdict(Counter)
    sets=defaultdict(list)
    ids={}
    route=[]
    walks=frames=active=0
    for site in SITES:
        for i in range(a.evl.c.infer.rec.N[site]):
            entry=cache.load(site,i,'phone',files)
            b=entry['base']
            enabled=False
            if site==l.SITE:
                o,enabled,_=l.imu('validation',i)
            if enabled:
                raw=l.learn.p.load((site,'validation',i),prepared)
                w={k:raw[k] for k in ('t','mag','valid')}
                inputs={k:entry[k] for k in ('base','v')}
                output=predict(engine,o,w,inputs)
                n=len(b)//2
                cut=lambda record:{k:x[:n] for k,x in record.items()}
                small=predict(engine,cut(o),cut(w),cut(inputs))
                for k,x in output.items():
                    np.testing.assert_allclose(x[:n],small[k],atol=1.e-7,rtol=0.)
                frames+=len(b)
                active+=1
            else:
                output={k:b for k in ('prior','prior_joint','flight_level','flight_joint','diagnostic')}
            walks+=1
            y=a.ev.truth(site,i)
            ix=entry['t'].searchsorted(y[1:,0],side='right')-1
            for k,x in output.items():
                records[k].append(a.ev.evaluate(entry['t'],x,y,entry['origin']))
                stats[k].update(movement(b,x,ix))
            change=np.diff(y[:,3])!=0
            mask=np.full(len(change),enabled)
            for name,s in [('active',mask),('change',change&mask),('same',~change&mask),('other',~mask)]:
                sets[name].append(s)
            points=a.ev.points(y)
            route.extend([ids.setdefault((site,min(points,points[::-1])),len(ids))]*(len(y)-1))
    data={k:np.vstack(v) for k,v in records.items()}
    values={}
    for k,x in data.items():
        subsets={name:a.subset(x,data['prior'],np.concatenate(masks)) for name,masks in sets.items()}
        values[k]=dict(scores=a.ev.tables(x),subsets=subsets,switches=stats[k]['switches'],
                       paired=a.ev.paired(data['prior'],x,np.array(route)))
        if k.startswith('prior'):
            check(values[k]==read('arrival')['values'][k],'First comparison changed')
        print(k,values[k]['scores']['floor_count'],values[k]['scores']['pass5'],subsets['change'],
              subsets['same'],stats[k],flush=True)
    check(walks==63 and len(route)==691 and len(ids)==25 and active==12 and frames==15101 and
          signature()==src and files==cache.ready('phone') and prepared==l.learn.p.ready(),
          'Input or coverage change')
    save('recheck',dict(source=src,walks=walks,active=active,frames=frames,routes=len(ids),
                         policy=engine[5],diagnostic=engine[6],stats=stats,values=values))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
