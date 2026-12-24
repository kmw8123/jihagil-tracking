"""Score held-participant development records without resetting position or heading."""
from collections import Counter, defaultdict
import json
import numpy as np
from carry_accumulation import sensors, report
from . import model as m
from .model import require, tr

OUT = m.HERE/'aggregate.json'
METHODS = ('still','inertial','learned','magnetic','scale','proposed')
GROUPS = ('hand_walk','pocket_walk','hand_run','pocket_run')


def source():
    return m.source('study.py weights.json ../carry_accumulation/sensors.py ../carry_accumulation/report.py '
                    '../carry_accumulation/aggregate.json ../magnetic_carry/study.py ../carry_evidence/results.json')


def moves(acc,gyro,field,first,net,weights):
    v,x = m.inertial(acc,gyro,first,net)
    scale = m.corrected(v,x,weights['scale'])
    learned = m.corrected(v,x,weights['vector'])
    rot = 1.
    if field is not None:
        _,axes,_ = m.prior.project(acc,gyro)
        rot = sensors.magnetic_rotation(field,axes,2*first,2)
    return dict(still=np.zeros_like(v),inertial=v,learned=learned,magnetic=v*rot,
                scale=scale*rot,proposed=learned*rot)


def simulate(w,field,net,weights):
    first,orientation,truth = tr.reference(w)
    require(first is not None,'Changed launch coverage')
    pred = moves(w.acc,w.gyro,field,first,net,weights)
    cut = max(first+1.25,.5*(first+min(w.acc[-1,0],w.gyro[-1,0])))
    clip = lambda z:z[z[:,0]<=cut] if z is not None else None
    short = moves(clip(w.acc),clip(w.gyro),clip(field),first,net,weights)
    for key,arr in short.items():
        require(0<len(arr)<len(pred[key]),'Bad prefix')
        np.testing.assert_allclose(arr,pred[key][:len(arr)],rtol=0,atol=1.e-8)
    xy,_,_ = w.grid()
    z = (xy[:,0]+1j*xy[:,1])[2*first:]
    ok = truth['half'][1][2*first:]
    n = len(ok)
    require(all(len(a)>=n and np.isfinite(a).all() for a in pred.values()),'Bad prediction')
    # Use the initial orientation only for expressing labelled positions in the launch frame.
    y = (z-z[0])*orientation.conjugate()
    endpoints = {k:np.r_[0j,p[:n].cumsum()] for k,p in pred.items()}
    return y,ok,endpoints


def score(y,ok,pos,h=0,step=1):
    """Windows are differences of continuous trajectories. No label enters the trajectories."""
    require(len(y)==len(ok)+1 and all(p.shape==y.shape and np.isfinite(p).all()
            for p in pos.values()),'Invalid series')
    if h:
        i,j,excluded = m.intervals(ok,h,step)
    else:
        j = np.flatnonzero(np.isfinite(y[1:]))+1
        i = np.zeros_like(j)
        excluded = len(ok)-len(j)
    target = y[j]-y[i]
    distance = abs(target)
    path = np.r_[0.,np.where(ok,abs(np.diff(y)),0.).cumsum()]
    travel = path[j]-path[i] if h else np.full(len(j),np.nan)
    require(np.isfinite(target).all(),'Missing labels')
    err = {k:abs(p[j]-p[i]-target) for k,p in pos.items()}
    np.testing.assert_allclose(distance,err['still'],rtol=0,atol=1.e-8)
    return err,travel,excluded


def summarize(batch,far):
    matrices = [(e,d,e['still']>=5 if far else np.ones(len(d),bool)) for e,d,_ in batch]
    n = sum(int(mask.sum()) for _,_,mask in matrices)
    result = dict(n=n,records=sum(int(mask.any()) for _,_,mask in matrices))
    if not far:
        result['excluded'] = sum(missing for _,_,missing in batch)
    if not n:
        return result
    errors = {k:np.concatenate([e[k][mask] for e,_,mask in matrices]) for k in METHODS}
    travel = np.concatenate([d[mask] for _,d,mask in matrices])
    if np.isfinite(travel).all():
        result['mean_path'] = round(float(travel.mean()),5)
    result['scores'] = {k:report.stats(e) for k,e in errors.items()}
    for k in ('proposed','learned'):
        ref = 'magnetic' if k=='proposed' else 'inertial'
        result['scores'][k] = report.compare(errors[k],errors[ref])
    result['closer_than_still'] = int((errors['proposed']<errors['still']).sum())
    return result


def run():
    weights = json.loads(m.WEIGHTS.read_text('utf8'))
    document = json.loads(tr.WEIGHTS.read_text('utf8'))
    require(weights['source']==m.source() and document['source']==tr.source(),'Changed training')
    models = document['models']
    split = tr.Split()
    count = 0
    for w in tr.training():
        split.check(w,True)
        count += 1
    require(count==75 and len(split.people)==9,'Training cohort')
    src = source()
    print('Frozen model verified',flush=True)
    table = defaultdict(lambda:defaultdict(list))
    people = defaultdict(set)
    counts = Counter()
    original = defaultdict(list)
    for w,field in sensors.paired():
        split.check(w,False)
        people[w.dataset].add(w.person)
        group = w.mode.split('_')[0]+('_run' if w.mode.endswith('_running') else '_walk')
        require(group in GROUPS,'Unknown carry mode')
        counts[group]+=1
        y,ok,pred = simulate(w,field,models['half'],weights)
        launch = score(y,ok,pred)
        original[w.dataset,w.mode].append(launch)
        for key in ('all',group):
            table['launch'][key].append(launch)
        for h in m.DURATIONS:
            for name,step in [('block',h),('rolling',1)]:
                window = score(y,ok,pred,h,step)
                for key in ('all',group):
                    table[name+str(h)][key].append(window)
        if sum(counts.values())%10==0:
            print('Compared',sum(counts.values()),flush=True)
    check_prior(original)
    groups = {period:{g:dict(all=summarize(b,False),far=summarize(b,True)) for g,b in by.items()}
              for period,by in table.items()}
    return dict(source=src,training=weights['counts'],people={k:len(v) for k,v in people.items()},
                records=dict(counts),groups=groups)


def check_prior(original):
    base = json.loads(report.OUTPUT.read_text('utf8'))['groups']
    require(len(original)==11,'Prior conditions')
    for (site,mode),b in original.items():
        expected = base[site][mode]['half']
        got = summarize(b,False)
        require(got['n']==expected['n'] and got['excluded']==expected['excluded'],'Changed coverage')
        for name,prior in [('still','still'),('inertial','corrected'),('magnetic','magnetic')]:
            stats = expected['scores'][prior]
            require(all(stats[k]==v for k,v in got['scores'][name].items()),'Prior replay changed')


def verify(doc):
    require(doc['source']==source() and doc['training']==json.loads(m.WEIGHTS.read_text('utf8'))['counts']
            and doc['people']=={'OxIOD':1,'WU':2,'Tyrex':1} and sum(doc['records'].values())==43,
            'Changed input')
    groups = doc['groups']
    require(len(groups)==7 and groups['launch']['all']['all']['n']==16833
            and groups['launch']['all']['all']['excluded']==24,'Result population')
    for g in groups.values():
        require(set(g)=={'all',*GROUPS},'Missing mode')
        for name,entries in g.items():
            for key,row in entries.items():
                n = row['n']
                require(0<=n<=entries['all']['n'] and 0<=row['records']<=n,'Subset bounds')
                if not n:
                    continue
                s = row['scores']
                for k in METHODS:
                    a = s[k]
                    require(0<=a['pass3']<=a['pass5']<=n and a['mae']>=0 and a['p90']>=0,'Metrics')
                if key=='far':
                    require(s['still']['pass3']==0 and s['still']['mae']>=5.,'Distance gate')
                for k,baseline in [('proposed','magnetic'),('learned','inertial')]:
                    for r in ('3','5'):
                        a,b = s[k],s[baseline]
                        require(a['pass'+r]+a['loss'+r]==b['pass'+r]+a['gain'+r] and
                                0<=a['gain'+r]<=n-b['pass'+r] and 0<=a['loss'+r]<=b['pass'+r],
                                'Unpaired scores')
        for key,whole in g['all'].items():
            require(whole['n']==sum(g[n][key]['n'] for n in GROUPS),'Missing group')
            if whole['n']:
                for k in METHODS:
                    for metric in ('pass3','pass5'):
                        require(whole['scores'][k][metric]==sum(g[n][key]['scores'][k][metric]
                                for n in GROUPS if g[n][key]['n']),'Inconsistent numerator')


def main():
    doc = run()
    verify(doc)
    tr.freeze(OUT,doc)
    for h,g in doc['groups'].items():
        print(h,g['all']['all']['n'],g['all']['far']['n'],g['all']['all']['scores']['magnetic'],
              g['all']['all']['scores']['proposed'],flush=True)


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        main()
