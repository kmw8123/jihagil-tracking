"""Generate every development screen before reading marker times or labels."""
from collections import Counter,defaultdict
import sys
import numpy as np
from threadpoolctl import threadpool_limits
from segment_motion import evaluation as prior
from . import engine,fit,model as m,check,save,read,stamp,MODES

ev=prior.ev
NAMES=('primary','fixed','positive')


def version(mode,key):
    src=fit.version()|stamp('evaluate.py engine.py fit-'+key+'.json weights-'+key+'.json '
        '../segment_motion/evaluation.py ../segment_motion/prepare.py ../segment_motion/streams.json '
        '../tracking/evaluate.py ../route_transfer/evaluate.py ../recorder_channels/evaluate.py '
        '../paired/score.py ../future_risk/result-'+mode+'.json ../drift_axes/aggregate.json')
    if mode!='research':
        src|=stamp('../segment_motion/cache.py ../segment_motion/input-'+mode+'.json')
    return src


def play(a,view,old,predict,boundary,n):
    q={k:a[k][:(n+1)//2] if k in ('z','score') else a[k][:n]
       for k in ('s','t','v','z','score')}
    choice=m.rank(q,view[:n],old[:n],predict)
    arms={'primary':boundary,'fixed':.05,'positive':0.}
    return choice,{k:m.display(q,old[:n],choice,v) for k,v in arms.items()}


def forecast(mode,predict,boundary):
    records=[]
    counts=Counter()
    activity=Counter()
    for s,i,a,view,old,origin in prior.inputs(mode):
        choice,arms=play(a,view,old,predict,boundary,len(old))
        for n in (len(old)//2,len(old)//2+1):
            p,d=play(a,view,old,predict,boundary,n)
            for x,y in zip(choice,p,strict=True):
                np.testing.assert_array_equal(x[:n],y)
            for k,x in d.items():
                np.testing.assert_array_equal(arms[k][0][:n],x[0])
            counts.update(cuts=1)
        screens=dict(previous=old)
        for k,(path,num) in arms.items():
            screens[k]=path
            activity[k]+=num
        point,gain,col=choice
        available=gain>boundary
        counts.update(walks=1,ticks=len(view),eligible=int(np.isfinite(gain).sum()),
                chosen=int(available.sum()),half=int((available&(col<len(m.LAGS))).sum()))
        for lag in m.LAGS:
            counts['lag'+str(lag)]+=int((available&(m.LAGS[col%len(m.LAGS)]==lag)).sum())
        records.append((s,i,a['t'],origin,screens,choice))
        if i==0:
            print(mode,'replay',s,counts['ticks'],flush=True)
    return records,counts,activity


def grade(mode,records,boundary):
    tables=defaultdict(list)
    motion=defaultdict(Counter)
    labels=defaultdict(list)
    ids=[]
    routes={}
    for site,i,t,origin,screens,choice in records:
        y=ev.truth(site,i)
        way=ev.points(y)
        ids.extend([routes.setdefault((site,min(way,way[::-1])),len(routes))]*(len(y)-1))
        changed=np.diff(y[:,3])!=0
        multi=np.full(len(changed),changed.any())
        labels['all'].append(np.ones(len(changed),bool))
        labels['multi'].append(multi)
        labels['single'].append(~multi)
        labels['changed'].append(changed)
        if mode!='external':
            labels['hand_protocol'].append(np.full(len(changed),site in ('2018','2019')))
        for name,screen in screens.items():
            motion[name].update(ev.motion(screens['previous'],screen))
            tables[name].append(ev.evaluate(t,screen,y,origin))
        # Instantaneous decisions are a diagnostic only: no movement limit or persistence.
        point,gain,_=choice
        mask=gain>boundary
        proposed=screens['previous'].copy()
        proposed[mask,:2]=np.c_[point.real[mask],point.imag[mask]]
        tables['instant'].append(ev.evaluate(t,proposed,y,origin))
    joined={k:np.vstack(rows) for k,rows in tables.items()}
    groups={}
    for key,parts in labels.items():
        mask=np.concatenate(parts)
        if not mask.any():
            continue
        route=np.unique(np.asarray(ids)[mask],return_inverse=True)[1]
        scores={k:ev.tables(x[mask]) for k,x in joined.items()}
        delta={k:ev.paired(joined['previous'][mask],x[mask],route) for k,x in joined.items()
               if k!='previous'}
        groups[key]=dict(scores=scores,delta=delta,routes=len(set(route)))
    prior_report=read('../future_risk/result-'+mode)
    for key in prior_report['groups']:
        base=prior_report['groups'][key]
        check(base['scores']['previous']==groups[key]['scores']['previous'] and
              base['routes']==groups[key]['routes'],'Different prior')
    check(prior_report['motion']['previous']==motion['previous'],'Different motions')
    print(mode,[(k,a['pass3'],a['pass5'],groups['multi']['scores'][k]['pass5'],
                a['p90_m'],motion[k]['reverse']) for k,a in groups['all']['scores'].items()
                if k!='instant'],flush=True)
    return dict(groups=groups,motion=motion)


def main(mode):
    check(mode in MODES,'Unexpected input')
    key='phone' if mode=='phone' else 'research'
    src=version(mode,key)
    portable,boundary=fit.load(key)
    native=engine.compile_bank(read('weights-'+key)['model'])
    checked=0
    def predict(x):
        nonlocal checked
        out=native(x)
        if checked<2048:
            m0=min(2048-checked,len(out))
            np.testing.assert_allclose(out[:m0],portable(x[:m0]),rtol=0.,atol=1.e-12)
            checked+=m0
        return out
    records,counts,activity=forecast(mode,predict,boundary)
    check(counts['walks']==(9 if mode=='external' else 63) and
          counts['ticks']==(14739 if mode=='external' else 56533),'Coverage changed')
    counts['parity']=checked
    report=grade(mode,records,boundary)
    check(src==stamp(' '.join(src)),'Inputs changed')
    save('result-'+mode,dict(source=src,mode=mode,threshold=boundary,primary='primary',
                             counts=counts,activity=activity,**report))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
