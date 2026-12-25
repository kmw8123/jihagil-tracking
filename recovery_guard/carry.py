"""Fixed transfer comparison on the existing 43 optical-reference development walks."""
from collections import Counter,defaultdict
import json
from hashlib import sha256

import numpy as np
from threadpoolctl import threadpool_limits
from carry_horizon import study as old
from carry_sources import study as coverage
from .run import HERE, require, from_existing, response, prev
from . import run as study

OUT = HERE/'carry.json'
KEYS = ('start','straight5')


def transfer(v, weights):
    """Same first nine columns as recovery_map.response.features. No radio channels."""
    q = np.asarray(weights)
    require(q.shape==(9,2) and v.ndim==1 and len(v)>0 and np.isfinite(v).all(),'Velocity input')
    fast = np.clip((abs(v)-.50)/.30,-1.,1.)
    x = [v,v*fast,v*fast**2]
    for lag in (1,2,4,6,10,16):
        x.append(v-v[np.maximum(np.arange(len(v))-lag,0)])
    a = np.column_stack(x) @ (q[:,0]+1j*q[:,1])
    return a/np.maximum(1.,abs(a)/1.5)


def signature():
    return prev.stamp('../recovery_guard/carry.py ../recovery_guard/CARRY.md '
                      '../carry_horizon/study.py ../carry_horizon/aggregate.json '
                      '../carry_sources/study.py ../carry_sources/aggregate.json '
                      '../carry_cap/records.py coefficients.json response.py')


def summarize(series):
    arrays = np.vstack([a for a in series if len(a)])
    study.require(np.isfinite(arrays).all(),'Invalid predictions')
    base,new = arrays.T
    def stats(a):
        return dict(mean=round(float(np.mean(a)),5),median=round(float(np.median(a)),5),
                    p90=round(float(np.percentile(a,90)),5),
                    over10=int((a>10.).sum()),pass3=int((a<=3.).sum()),pass5=int((a<=5.).sum()))
    return dict(points=len(arrays),records=sum(int(bool(len(a))) for a in series),
                magnetic=stats(base),response=stats(new),
                gain5=int(((base>5.)&(new<=5.)).sum()),loss5=int(((base<=5.)&(new>5.)).sum()))


def verify(doc):
    historical = json.loads(old.OUT.read_text('utf8'))
    prior = json.loads(coverage.OUT.read_text('utf8'))
    old.verify(historical)
    coverage.verify(prior)
    require(doc['source']==signature() and len(doc['signature'])==64
            and doc['records']==historical['records'] and doc['people']==historical['people']
            and doc['prefixes']==43, 'Transfer scope')
    for regime in KEYS:
        groups = doc['metrics'][regime]
        for key in ('all',*old.GROUPS):
            g = groups[key]
            if regime=='start':
                expected = historical['groups']['launch'][key]['all']['n']
            else:
                expected = prior['rows'][key]['straight5']
            require(g['points']==expected and g['magnetic']['pass5']+g['gain5']-g['loss5']
                    ==g['response']['pass5'],'Transfer counts')
            for name in ('magnetic','response'):
                r = g[name]
                require(0<=r['pass3']<=r['pass5']<=g['points']-r['over10']<=g['points'],'Transfer bounds')


def main():
    src = signature()
    from_existing()
    coeff = json.loads(response.WEIGHTS.read_text('utf8'))['coefficients']['response']
    weights = json.loads(old.m.WEIGHTS.read_text('utf8'))
    trained = json.loads(old.tr.WEIGHTS.read_text('utf8'))
    require(weights['source']==old.m.source() and trained['source']==old.tr.source(),'Training weights')
    split = old.tr.Split()
    count = 0
    for w in old.tr.training():
        split.check(w,True)
        count += 1
    require(count==75 and len(split.people)==9,'Training cohort')
    people = defaultdict(set)
    records = Counter()
    paths = []
    digest = sha256()
    for w,field in old.sensors.paired():
        split.check(w,False)
        people[w.dataset].add(w.person)
        group = w.mode.split('_')[0]+('_run' if w.mode.endswith('_running') else '_walk')
        require(group in old.GROUPS,'Unknown placement')
        records[group] += 1
        y,ok,pred = old.simulate(w,field,trained['models']['half'],weights)
        _,good,jumps = w.grid()
        clean,_ = coverage.continuity(w,good,jumps)
        clean = clean[len(clean)-len(ok):]
        original = pred['magnetic']
        v = np.diff(original)
        q = transfer(v,coeff)
        np.testing.assert_allclose(q[:len(v)//2],transfer(v[:len(v)//2],coeff),rtol=0,atol=1.e-8)
        positions = np.column_stack([original,np.r_[0j,q.cumsum()]])
        positions.setflags(write=False)
        digest.update(np.rint(positions.view('f8')*1.e6).astype('<i8').tobytes())
        paths.append((group,y,clean,positions))
        if len(paths)%10==0:
            print('Placement',len(paths),flush=True)
    require(src==signature() and len(paths)==43,'Changed placement input')
    frozen = digest.hexdigest()
    batches = {k:defaultdict(list) for k in KEYS}
    for group,y,clean,pos in paths:
        require(not pos.flags.writeable,'Unfrozen transfer')
        j = np.flatnonzero(np.isfinite(y[1:]))+1
        start = abs(pos[j]-y[j,None])
        i,l = np.array(coverage.windows(y,clean,5.,.90),int).reshape(-1,2).T
        straight = abs((pos[l]-pos[i])-(y[l]-y[i])[:,None])
        for name in ('all',group):
            batches['start'][name].append(start)
            batches['straight5'][name].append(straight)
    metrics = {k:{g:summarize(values) for g,values in batches[k].items()} for k in KEYS}
    doc = dict(source=src, signature=frozen, records=dict(records), prefixes=len(paths),
               people={k:len(v) for k,v in people.items()}, metrics=metrics)
    verify(doc)
    prev.old.save(OUT,doc)
    for regime,groups in metrics.items():
        for k,g in groups.items():
            print(regime,k,g)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
