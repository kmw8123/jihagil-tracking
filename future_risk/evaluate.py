"""Create every display and alert before using the existing development markers."""
from collections import Counter,defaultdict
import sys
import numpy as np
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from segment_motion import evaluation as prior
from . import check,read,save,stamp,features as ft,controller as ctrl,fit,trees

ev=prior.ev
MODES=('research','phone','external')
NAMES=('warn4','warn8','gain4','gain8')


def version(mode,key):
    names=('evaluate.py controller.py trees.py training-'+key+'.json weights-'+key+'.json '
           '../segment_motion/evaluation.py ../segment_motion/prepare.py ../segment_motion/streams.json '
           '../history_rank/metrics.json ../history_rank/evaluate.py ../route_transfer/evaluate.py '
           '../recorder_channels/evaluate.py ../tracking/evaluate.py ../paired/score.py')
    if mode!='research':
        names+=' ../segment_motion/cache.py ../segment_motion/input-'+mode+'.json'
    return fit.version()|stamp(names)


def forecast(mode,models):
    counts=Counter()
    activity=defaultdict(Counter)
    records=[]
    for site,i,a,view,old,origin in prior.inputs(mode):
        n=len(view)
        def run(length):
            return ctrl.predict(a,view,old,mode!='phone',models,length)
        paths,probs,stats=run(n)
        for cut in (n//2,n//2+1):
            early,p,_=run(cut)
            for x,y in ((early,paths),(p,probs)):
                for k in x:
                    np.testing.assert_array_equal(x[k],y[k][:cut])
            counts.update(cuts=1)
        for k in paths:
            activity[k].update(stats[k])
        for sec,r in probs.items():
            alarm=r>=models[sec]['cutoff']
            counts['alarm'+str(sec)]+=int(alarm.sum())
            counts['onsets'+str(sec)]+=int(np.sum(alarm & ~np.r_[False,alarm[:-1]]))
        records.append((site,i,a['t'],origin,dict(base=view,previous=old,**paths),probs))
        counts.update(walks=1,ticks=n)
        if i==0:
            print(mode,site,counts['ticks'],flush=True)
    return records,counts,activity


def warnings(errors,probs,cutoff):
    right=errors[:,1]==1
    miss=right&(errors[:,0]>5.)
    ok=right&~miss
    available=right&np.isfinite(probs)
    yes=probs>=cutoff
    hit=int((miss&yes).sum())
    false=int((ok&yes).sum())
    y=miss[available]
    p=probs[available]
    return dict(total=len(errors),same=int(right.sum()),miss=int(miss.sum()),
                alarm=int(yes.sum()),hit=hit,false=false,other=int((~right&yes).sum()),
                recall=round(hit/max(1,int(miss.sum())),6),
                precision=round(hit/max(1,hit+false),6),
                unavailable=int((right&~available).sum()),lost=int((miss&~available).sum()),
                available_miss=int(y.sum()),prevalence=round(float(y.mean()),6) if len(y) else None,
                ap=round(float(average_precision_score(y,p)),6) if y.any() else None,
                brier=round(float(((p-y)**2).mean()),6) if len(y) else None)


def grade(mode,records,models,counts,activity):
    tables=defaultdict(list)
    blocks=defaultdict(list)
    preds=defaultdict(list)
    motion=defaultdict(Counter)
    routes={}
    ids=[]
    for site,i,t,origin,paths,probs in records:
        y=ev.truth(site,i)
        way=ev.points(y)
        ids.extend([routes.setdefault((site,min(way,way[::-1])),len(routes))]*(len(y)-1))
        changed=np.diff(y[:,3])!=0
        for k,mask in [('all',np.ones(len(changed),bool)),('multi',np.full(len(changed),changed.any())),
                       ('single',np.full(len(changed),not changed.any())),('changed',changed)]:
            blocks[k].append(mask)
        for k,screen in paths.items():
            motion[k].update(ev.motion(paths['base'],screen))
            tables[k].append(ev.evaluate(t,screen,y,origin))
        for sec,proba in probs.items():
            _,j=ft.align(t,y[1:,0],sec)
            preds[sec].append(np.where(j>=0,proba[np.maximum(j,0)],np.nan))
    joint={k:np.vstack(rows) for k,rows in tables.items()}
    out={}
    for key,parts in blocks.items():
        mask=np.concatenate(parts)
        if not mask.any():
            continue
        groups=np.unique(np.asarray(ids)[mask],return_inverse=True)[1]
        scores={k:ev.tables(x[mask]) for k,x in joint.items()}
        delta={k:ev.paired(joint['previous'][mask],joint[k][mask],groups) for k in NAMES}
        alerts={sec:{k:warnings(joint[k][mask],np.concatenate(rows)[mask],models[sec]['cutoff'])
                    for k in ('base','previous')} for sec,rows in preds.items()}
        out[key]=dict(scores=scores,delta=delta,alerts=alerts,routes=len(set(groups)))
    ref=read('../history_rank/metrics')['modes'][mode]
    scores=out['all']['scores']
    check(scores['previous']==ref['scores'][ref['primary']] and scores['base']==ref['scores']['baseline']
          and len(routes)==ref['routes'] and counts['walks']==ref['walks']
          and counts['ticks']==(14739 if mode=='external' else 56533),'Mismatched baseline')
    print(mode,[(k,a['pass3'],a['pass5'],out['multi']['scores'][k]['pass5'],
                a['p90_m'],motion[k]['reverse']) for k,a in scores.items()],flush=True)
    print('warnings',[(sec,a['previous']['hit'],a['previous']['false'])
          for sec,a in out['multi']['alerts'].items()],flush=True)
    return dict(groups=out,counts=counts,activity=activity,motion=motion)


def main(mode):
    check(mode in MODES,'Unknown data stream')
    key='phone' if mode=='phone' else 'research'
    src=version(mode,key)
    check(read('training-'+key)['source']==fit.version(),'Training changed')
    models=trees.load(key)
    records,counts,activity=forecast(mode,models)
    report=grade(mode,records,models,counts,activity)
    check(src==stamp(' '.join(src)),'Sources changed')
    save('result-'+mode,dict(mode=mode,source=src,model=key,primary='warn4',**report))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
