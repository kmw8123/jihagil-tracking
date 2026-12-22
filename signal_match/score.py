"""Reference scoring only. Inputs to predictor contain no validation label sequence."""
from collections import defaultdict
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from paired.score import tables,evaluate
from .extract import YEARS,HERE,ROOT
from .train import MODES,VAL,source,observations,verify,checksum,train_fixes,lock
from .baseline import path
from .align import load,likelihood,votes,shift


def predict(d,models,features):
    result = dict(plain=d['plain'],prior=d['prior'])
    for k in MODES:
        pts,p = likelihood(models[k],features[k])
        offsets,weights = votes(d['prior'],d['v'],pts,p)
        result[k] = shift(d['prior'],offsets,weights,d['t'],d['start'][0],complex(d['ref'].item()))
    return result


def seq(y):
    return tuple(map(tuple,np.round(y[:,1:4],7)))


def undirected(q):
    return min(q,q[::-1])


@lru_cache(None)
def known(year):
    fixes,edges,routes = set(),set(),set()
    for y in train_fixes(year):
        q = seq(y)
        fixes.update(q)
        edges.update(undirected(a) for a in zip(q,q[1:]))
        routes.add(undirected(q))
    return fixes,edges,routes


def grade(job,d,paths):
    yr,_,i = job
    with np.load(source(job),allow_pickle=False) as f:y=f['POSI']
    s = {k:evaluate(d['t'],v,y,d['origin']) for k,v in paths.items()}
    jump = {k:int((np.linalg.norm(np.diff(v[:,:2],axis=0),axis=1)>3.).sum()) for k,v in paths.items()}
    base = s['prior']
    past = np.r_[False,base[:-1,0]>5.]
    change = base[:,2]>0
    q = seq(y)
    fixes,edges,routes = known(yr)
    unreg = np.array([a not in fixes for a in q[1:]])
    unseen = np.array([undirected(a) not in edges for a in zip(q,q[1:])])
    after = np.r_[False,change[:-1]] & ~change
    masks = {'all':np.ones(len(past),bool),'later':y[1:,0]-y[0,0]>60,
             'change':change,'after_change':after,'previous_xy_miss':past,
             'missing_pressure':np.full(len(past),not bool(d['pressure'])),
             'unseen_pair':unseen,'seen_pair':~unseen,'unregistered':unreg,
             'whole_route_seen':np.full(len(past),undirected(q) in routes)}
    return yr,undirected(q),s,masks,jump


def success(s):
    return (s[:,1]==1)&(s[:,0]<=5.)


def collect(rows):
    stats = {}
    subsets = {'all':rows, 'previous':[z for z in rows if z[0]!='2018']}
    subsets.update({yr:[z for z in rows if z[0]==yr] for yr in YEARS})
    for key,group in subsets.items():
        rec = defaultdict(list)
        for z in group:rec[(z[0],z[1])].append(z)
        info = dict(records=len(group),routes=len(rec))
        scores = {k:np.vstack([z[2][k] for z in group]) for k in group[0][2]}
        for kind in group[0][3]:
            mask = np.concatenate([z[3][kind] for z in group])
            if not mask.any():continue
            a = success(scores['prior'][mask])
            b = scores['prior'][mask,0]<=5.
            info[kind] = {}
            for name,m in scores.items():
                r = m[mask]
                c = success(r)
                e = r[:,0]<=5.
                n = dict(**tables(r),gain=int((~a&c).sum()),loss=int((a&~c).sum()),
                         xy_gain=int((~b&e).sum()),xy_loss=int((b&~e).sum()))
                if kind=='all':
                    n['jumps_over_3m'] = sum(z[4][name] for z in group)
                    means = [success(np.vstack([z[2][name] for z in g])).mean() for g in rec.values()]
                    n['per_route_pct'] = round(100*float(np.mean(means)),2)
                info[kind][name] = n
        stats[key] = info
    return stats


def run(yr):
    models = load(yr)
    rows = []
    for i in range(VAL[yr]):
        job = yr,'validation',i
        with np.load(path(job),allow_pickle=False) as f:d = dict(f)
        feat = observations(job,d['t'])
        result = predict(d,models,feat)
        rows.append(grade(job,d,result))
    return rows


def signature():
    s = {k:checksum(HERE/k) for k in ('score.py','align.py','baseline.py','training.json','training_lock.json')}
    s.update({k:checksum(ROOT/k) for k in ('corridor_axis/fusion.json','corridor_axis/soft.py',
                    'paired/score.py','tracking/evaluate.py','heading_drift/stable.py')})
    return s


def check(stats):
    prior = json.loads((ROOT/'corridor_axis/fusion.json').read_text('utf8'))
    for a,b in [('previous','assisted'),('2018','2018'),('2022','radio2022')]:
        r = stats[a]['all']['prior']
        for k in ('pass5','pass3','floor_count','missing','p90_m','median_m','jumps_over_3m'):
            assert prior[b]['all']['tapered'][k]==r[k],(a,k,r[k])
    assert stats['all']['all']['prior']['references']==691


if __name__=='__main__':
    verify(HERE/'training_lock.json',lock())
    verify(HERE/'validation_lock.json',signature())
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = [r for group in pool.map(run,YEARS) for r in group]
    stats = collect(rows)
    check(stats)
    for yr,z in stats.items():
        print(yr,[(k,m['pass5'],m['pass3'],m['p90_m']) for k,m in z['all'].items()])
    verify(HERE/'validation.json',stats)
