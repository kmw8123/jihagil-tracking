"""Three fixed, participant-disjoint folds within the previous training pool only."""
import numpy as np
from hashlib import sha256
from threadpoolctl import threadpool_limits

from . import model, signals, run, review
from .signals import HERE, require, prior

PATH=HERE/'cross.json'


def groups(who,truth):
    people=set(who)
    riders=set(who[truth!=0])
    result=np.empty(len(who),int)
    for part in (riders,people-riders):
        ordered=sorted(part,key=lambda name:sha256(('lift-v1|'+str(name)).encode()).digest())
        for j,name in enumerate(ordered):
            result[who==name]=j%3
    for k in range(3):
        require(not set(who[result==k])&set(who[result!=k]),'Participant overlap')
    return result


def trial():
    run.verify(review.read(run.REPORT))
    raw,digest=signals.cache('train')
    require(digest==review.read(run.TRAIN)['input'],'Training digest')
    _,y,who,activities=prior.rows('train',prior.assignment())
    truth=run.directions(y)
    fold=groups(who,truth)
    rows=[None]*len(raw)
    folds=[]
    for k in range(3):
        train=np.where(fold!=k)[0]
        dev=np.where(fold==k)[0]
        learner,info=model.fit((raw[i] for i in train),truth[train])
        for batch in range(0,len(dev),40):
            indices=dev[batch:batch+40]
            proposals=[model.pairs(raw[i]) for i in indices]
            for i,p,s in zip(indices,proposals,model.predict(learner,proposals),strict=True):
                require(rows[i] is None,'Scored twice')
                events=model.decide(p,s)
                events.setflags(write=False)
                rows[i]=(events,0)
        folds.append(dict(weights=info['weights'],records=len(dev),
                          people=len(set(who[dev])),riders=len(set(who[dev][truth[dev]!=0]))))
        print('Completed fold',k+1,flush=True)
    require(all(r is not None for r in rows),'Unscored rows')
    return dict(source=review.stamp(HERE/'cross.py'),plan=review.stamp(review.PLAN),
                model_source=run.source(),original=review.stamp(run.TRAIN),signature=run.signature(rows),
                train_only=True,independent_test=False,station_accuracy=False,folds=folds,
                stream=run.score(truth,who,activities,run.flags(rows,'stream')))


def verify(doc):
    run.verify(review.read(run.REPORT))
    require(doc['source']==review.stamp(HERE/'cross.py') and doc['plan']==review.stamp(review.PLAN)
            and doc['model_source']==run.source() and doc['original']==review.stamp(run.TRAIN)
            and doc['train_only'] and not doc['independent_test'] and not doc['station_accuracy'],
            'Training-only diagnostic')
    folds=doc['folds']
    t=doc['stream']['totals']
    a=doc['stream']
    require(len(folds)==len(set(f['weights'] for f in folds))==3 and
            sum(f['people'] for f in folds)==63 and sum(f['riders'] for f in folds)==a['detected']['people']
            and sum(f['records'] for f in folds)==1489 and t['elevator']==239 and t['other']==1250
            and t['correct_direction_only']+t['opposite_at_least_once']+t['omitted']==239
            and a['detected']['gain']==t['correct_direction_only'] and a['alarms']['gain']==t['false_alarm']
            and a['opposite']['gain']==t['opposite_at_least_once'] and a['both']<=t['opposite_at_least_once'],
            'Invalid folds or outcomes')


def main():
    with threadpool_limits(limits=1):
        doc=trial()
        verify(doc)
        run.save(PATH,doc)
        print(doc['stream']['totals'])


if __name__=='__main__':
    main()
