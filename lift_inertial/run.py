"""Fit on 63 training participants, freeze time-ordered development outputs, then score."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

from . import model,signals
from .signals import HERE, prior, require

TRAIN=HERE/'fitted.json'
FROZEN=HERE/'freeze.json'
REPORT=HERE/'aggregate.json'
BASE=HERE.parent/'lift_link/full.json'
ARMS=('stream','whole_activity')


def source():
    names=('PLAN.md','__init__.py','signals.py','model.py','run.py','../carry_pressure/experiment.py',
           '../vertical_modes/prepare.py','../lift_link/full.json','../lift_link/detector.mjs')
    return {key:sha256((HERE/key).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for key in names}


def save(path,data):
    if path.is_file():
        require(json.loads(path.read_text('utf8'))==data,'Different fixed output '+path.name)
    else:
        with path.open('x',encoding='utf8',newline='\n') as f:
            f.write(json.dumps(data,indent=2,allow_nan=False)+'\n')


def directions(y):
    return np.where(y==3,1,np.where(y==4,-1,0))


def fit():
    pin=source()
    train,digest=signals.cache('train')
    _,labels,who,_=prior.rows('train',prior.assignment())
    require(len(train)==len(labels)==1489 and len(set(who))==63,'Training group')
    learner,info=model.fit(train,directions(labels))
    fitted=dict(source=pin,input=digest,records=len(train),participants=63,
                elevators=int((labels>=3).sum()),model=info,numpy=np.__version__,sklearn=sklearn.__version__)
    require(pin==source(),'Input changed')
    save(TRAIN,fitted)
    print('Training fixed',info,flush=True)
    return learner,fitted


def signature(rows):
    digest=sha256()
    for stream,whole in rows:
        require(not stream.flags.writeable,'Unfrozen display')
        digest.update(np.array([len(stream),whole],'<i8').tobytes())
        digest.update(stream.astype('<i8',copy=False).tobytes())
    return digest.hexdigest()


def replay(learner,fitted):
    require(json.loads(TRAIN.read_text('utf8'))==fitted,'Unfrozen model')
    raw,digest=signals.cache('validation')
    require(len(raw)==943 and fitted['input']!=digest,'Development scope')
    rows=[]
    candidate_count=0
    for first in range(0,len(raw),40):
        signals_in=raw[first:first+40]
        full=[model.pairs(s) for s in signals_in]
        part=[model.pairs(s[:len(s)//2]) for s in signals_in]
        entire=model.predict(learner,full)
        clipped=model.predict(learner,part)
        for s,p,q,v,u in zip(signals_in,full,part,entire,clipped,strict=True):
            n=len(s)//2
            np.testing.assert_array_equal(q.index,p.index[p.index<n])
            np.testing.assert_allclose(u,v[:len(u)],rtol=0,atol=1.e-10)
            stream=model.decide(p,v)
            np.testing.assert_array_equal(model.decide(q,u),stream[stream[:,0]<n])
            stream.setflags(write=False)
            rows.append((stream,model.offline(p,v)))
            candidate_count+=len(v)
    seal=dict(source=fitted['source'],model=fitted['model']['weights'],validation=digest,
              signature=signature(rows),prefix_checks=len(rows),candidates=candidate_count,
              bins=sum(map(len,raw)))
    require(source()==seal['source'],'Changed code')
    save(FROZEN,seal)
    print('Development decisions fixed',len(rows),flush=True)
    return rows,seal


def flags(rows,arm):
    require(arm in ARMS,'Unknown arm')
    if arm=='stream':
        return np.array([[(events[:,1]==d).any() for d in (1,-1)] for events,_ in rows],bool)
    return np.array([[label==d for d in (1,-1)] for _,label in rows],bool)


def score(target,who,acts,predicted):
    up,down=predicted.T
    use=target!=0
    wrong=((target>0)&down)|((target<0)&up)
    any_alarm=up|down
    correct=use & any_alarm & ~wrong
    missed=use & ~any_alarm
    other=~use
    def counts(t):
        return dict(n=int(t.sum()),participants=len(set(who[t])),
                    correct_direction_only=int(correct[t].sum()),opposite_at_least_once=int(wrong[t].sum()),
                    omitted=int(missed[t].sum()))
    def paired(t,out):
        return prior.delta(np.zeros(int(t.sum()),bool),out[t],who[t])
    totals=dict(elevator=int(use.sum()),other=int(other.sum()),
                false_alarm=int(any_alarm[other].sum()),correct_direction_only=int(correct.sum()),
                opposite_at_least_once=int(wrong.sum()),omitted=int(missed.sum()))
    detail={str(k):[int(any_alarm[t].sum()),int(t.sum())] for k in np.unique(acts[other])
               for t in [other&(acts==k)]}
    return dict(totals=totals,up=counts(target==1),down=counts(target==-1),
                both=int((use&up&down).sum()),other=detail,
                detected=paired(use,correct),opposite=paired(use,wrong),alarms=paired(other,any_alarm))


def grade(rows,seal):
    require(seal==json.loads(FROZEN.read_text('utf8')) and signature(rows)==seal['signature'],
            'Development outputs must be sealed')
    # Pressure eligibility and development truth enter only here, after the seal.
    x,y,who,activity=prior.rows('validation',prior.assignment())
    old=json.loads(BASE.read_text('utf8'))
    require(old['archive']==signals.prep.OFFICIAL and old['records']==len(rows)==len(y)
            and old['split']=='validation' and old['subjects']==len(set(who))==21,'Legacy split')
    groups={}
    target=directions(y)
    for k,t in [('insufficient_pressure',x[:,24]==0),('with_pressure',x[:,24]==1),
                ('all',np.ones(len(y),bool))]:
        pieces={arm:score(target[t],who[t],activity[t],flags(rows,arm)[t]) for arm in ARMS}
        pieces['prior']=old['seen'][k]
        pieces['unfiltered']=old['unfiltered'][k]
        pieces['people']=len(set(who[t]))
        groups[k]=pieces
    return dict(seal=seal,groups=groups,station_accuracy=False)


def verify(doc):
    fitted=json.loads(TRAIN.read_text('utf8'))
    seal=json.loads(FROZEN.read_text('utf8'))
    old=json.loads(BASE.read_text('utf8'))
    require(doc['seal']==seal and fitted['source']==seal['source']==source() and
            fitted['model']['weights']==seal['model'] and fitted['participants']==63 and
            fitted['records']==1489 and fitted['elevators']==239 and seal['prefix_checks']==943
            and not doc['station_accuracy'],'Model provenance')
    g=doc['groups']
    for key,n,r in [('insufficient_pressure',66,434),('with_pressure',59,384),('all',125,818)]:
        block=g[key]
        require(old['seen'][key]==block['prior'] and old['unfiltered'][key]==block['unfiltered']
                and block['prior']['elevator']==n and block['prior']['other']==r,'Legacy results')
        for arm in ARMS:
            a=block[arm]
            row=a['totals']
            require(row['elevator']==n and row['other']==r and
                    sum(v[0] for v in a['other'].values())==row['false_alarm'] and
                    sum(v[1] for v in a['other'].values())==r and
                    a['detected']['gain']==row['correct_direction_only'] and
                    a['opposite']['gain']==row['opposite_at_least_once'] and
                    a['alarms']['gain']==row['false_alarm'] and
                    a['up']['n']+a['down']['n']==n and
                    0<=a['both']<=row['opposite_at_least_once'] and
                    (arm=='stream' or a['both']==0),'Outcomes')
            names=('correct_direction_only','opposite_at_least_once','omitted')
            require(all(sum(a[d][j] for j in names)==a[d]['n'] for d in ('up','down'))
                    and all(a['up'][j]+a['down'][j]==row[j] for j in names),'Direction totals')
    for arm in ARMS:
        for k,v in g['all'][arm]['totals'].items():
            require(v==sum(g[x][arm]['totals'][k] for x in ('insufficient_pressure','with_pressure')),
                    'Subset accounting')


def main():
    with threadpool_limits(limits=1):
        doc=grade(*replay(*fit()))
        verify(doc)
        save(REPORT,doc)
    for name,g in doc['groups'].items():
        print(name,g['people'])
        for k in ARMS:
            print(k,g[k]['totals'])


if __name__=='__main__':
    main()
