"""Signed angle targets are used for scoring only after all sensor estimates are complete."""
from collections import defaultdict
import json

import numpy as np

from carry_cap.records import require,walks
from carry_vector import experiment as cv
from . import model
from .training import HERE,WEIGHTS,CLOCKS,fit,freeze,hashes,source,reference

OUTPUT = HERE/'aggregate.json'
METHODS = {'whole':('prior','prior_adjusted','raw','corrected'),'half':('raw','corrected')}


def version():
    return source() | hashes('weights.json experiment.py ../carry_vector/metrics.json')


def predict(acc,gyro,launch,prior,models):
    stream = model.sensors(acc,gyro,launch)
    result = {}
    for k in CLOCKS:
        s = stream[k]
        start = s['start']
        base = s['axis'][start:]
        new = model.infer(s,models[k])
        corrected = new.pop('axis')
        if k=='whole':
            length = prior.predict(s['speed'])[start:]
            new = dict(prior=length*base,prior_adjusted=length*corrected,**new)
        result[k] = dict(vectors=new,angles=dict(raw=base,corrected=corrected))
    return result


def intervals(d,ok,hz,pred):
    count = len(d)
    require(d.shape==ok.shape and ok.dtype==bool and hz in (1,2)
            and all(v.shape==(count,) and np.isfinite(v).all()
                    for arm in pred.values() for v in arm.values()),'Nonaligned prediction')
    out = {}
    for width in ((1,3,5) if hz==1 else (1,2,6,10)):
        j = np.arange(count//width*width).reshape(-1,width)
        use = j[ok[j].all(1)]
        z = d[use].sum(1)
        moving = abs(z)>=(.25 if width==1 and hz==2 else .5)
        def metric(v):
            p = v[use].sum(1)
            error = abs(p-z)
            return dict(vector=error,length=abs(abs(p)-abs(z)),
                        angle=cv.direction(p[moving],z[moving]))
        arms = {k:metric(v) for k,v in pred['vectors'].items()}
        out[str(width)] = dict(n=len(z),excluded=len(j)-len(z),moving=int(moving.sum()),arms=arms)
    # Relative changes do not need global heading or predicted distance.
    j = np.arange(0,count-1,2)
    active = ok & (abs(d)>=.5/hz)
    j = j[active[j] & active[j+1]]
    course = {}
    for k,u in pred['angles'].items():
        course[k] = dict(angle=cv.direction(u[active],d[active]),
                         change=cv.direction(u[j+1]*u[j].conj(),d[j+1]*d[j].conj()))
    return dict(windows=out,course=course)


def replay(w,prior,models):
    launch,heading,truth = reference(w)
    require(launch is not None,'Missing known launch')
    p = predict(w.acc,w.gyro,launch,prior,models)
    stop = min(w.acc[-1,0],w.gyro[-1,0])
    edge = max(launch+1.25,.5*(launch+stop))
    require(edge<stop,'Too short for prefix check')
    early = predict(w.acc[w.acc[:,0]<=edge],w.gyro[w.gyro[:,0]<=edge],launch,prior,models)
    result = {}
    for k,hz in [('whole',1),('half',2)]:
        start = launch*hz
        d,ok = truth[k]
        n = len(d)-start
        require(n>=hz*5,'Short scored trajectory')
        if k=='whole':
            axis,_ = cv.relative(cv.project(w.acc,w.gyro,len(d)),launch-1)
            np.testing.assert_allclose(p[k]['angles']['raw'][:n],axis[start:],atol=1.e-9,rtol=0.)
        for arm,views in p[k].items():
            for key,full in views.items():
                small = early[k][arm][key]
                require(0<len(small)<len(full),'Bad truncation')
                np.testing.assert_allclose(small,full[:len(small)],atol=1.e-8,rtol=0.)
                views[key] = full[:n]*heading
        result[k] = intervals(d[start:],ok[start:],hz,p[k])
    return result


def summary(rows,k):
    windows = {}
    stats = lambda values: cv.measure(values) if len(values) else None
    for width in rows[0]['windows']:
        seq = [r['windows'][width] for r in rows]
        win = {s:sum(r[s] for r in seq) for s in ('n','moving','excluded')}
        arms = {}
        for key in METHODS[k]:
            arms[key] = {s:stats(np.concatenate([r['arms'][key][s] for r in seq]))
                         for s in ('vector','length','angle')}
        windows[width] = dict(win,arms=arms)
    angles = {}
    for name in ('raw','corrected'):
        angles[name] = {}
        for label in ('angle','change'):
            values = np.concatenate([r['course'][name][label] for r in rows])
            angles[name][label] = dict(n=len(values),stats=stats(values))
    return dict(windows=windows,angles=angles)


def macro(groups):
    result = {}
    for key in CLOCKS:
        rows = [r[key] for v in groups.values() for r in v.values()]
        def average(matrix):
            a,b = np.asarray(matrix).T
            return dict(raw=round(float(a.mean()),5),corrected=round(float(b.mean()),5),
                        improved=int((b<a).sum()),worse=int((b>a).sum()))
        result[key] = {}
        for label in ('angle','change'):
            result[key][label] = average([[r['angles'][a][label]['stats']['mae']
                                           for a in ('raw','corrected')] for r in rows])
        for width in rows[0]['windows']:
            result[key]['ticks_'+width] = average([[r['windows'][width]['arms'][a]['vector']['mae']
                                                     for a in ('raw','corrected')] for r in rows])
    return result


def verify(doc):
    require(doc['source']==version(),'Source drift')
    model_doc = json.loads(WEIGHTS.read_text('utf8'))
    require(model_doc['source']==source() and model_doc['people']==9
            and model_doc['counts']['WU_records']==73 and model_doc['counts']['Tyrex_records']==2,
            'Training coverage')
    old = json.loads((cv.HERE/'metrics.json').read_text('utf8'))['development']
    groups = doc['groups']
    require(doc['people']==dict(WU=2,OxIOD=1,Tyrex=1)
            and {ds:sum(r['records'] for r in v.values()) for ds,v in groups.items()}
            ==dict(WU=26,OxIOD=15,Tyrex=2),'Development coverage')
    for ds,modes in groups.items():
        for mode,row in modes.items():
            for key in CLOCKS:
                arm = row[key]
                for width,w in arm['windows'].items():
                    require(set(w['arms'])==set(METHODS[key]) and 0<w['moving']<=w['n']
                            and w['excluded']>=0,'Bad windows')
                    if width=='1':
                        for branch in ('raw','corrected'):
                            require(arm['angles'][branch]['angle']['n']==w['moving'],'Bad count')
                        require(w['arms']['raw']['length']==w['arms']['corrected']['length'],
                                'Direction changed step length')
                    if ds=='Tyrex' and key=='whole':
                        prior = old[mode.split('_')[0]]
                        hit = prior['intervals'][width]
                        control = hit['scores']['speed']
                        v = w['arms']['prior']
                        require((w['n'],w['moving'],w['excluded'])==(hit['n'],hit['angle_n'],hit['excluded'])
                                and v['angle']==control['angle_deg'] and v['length']==control['length_m']
                                and v['vector']==control['vector_m'],'Changed carry_vector baseline')
                        require(arm['angles']['raw']['change']['stats']==prior['course']['angle_change_deg']['speed'],
                                'Changed turn metric')
    require(doc['macro']==macro(groups),'Changed macro metrics')


def main():
    split,prior,trained = fit()
    print('Fit and numeric weights checked',flush=True)
    stamp = version()
    models = trained['models']
    buckets = defaultdict(lambda:defaultdict(list))
    people = defaultdict(set)
    for i,w in enumerate(walks(),1):
        split.check(w,False)
        people[w.dataset].add(w.person)
        buckets[w.dataset][w.mode].append(replay(w,prior,models))
        if i%10==0:
            print('Compared',i,flush=True)
    groups = {ds:{mode:dict(records=len(rows),
                  **{k:summary([r[k] for r in rows],k) for k in CLOCKS})
                  for mode,rows in modes.items()} for ds,modes in buckets.items()}
    doc = dict(groups=groups,macro=macro(groups),source=stamp,people={k:len(p) for k,p in people.items()})
    verify(doc)
    freeze(OUTPUT,doc)
    print('Verified all records and the reference model')


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        main()
