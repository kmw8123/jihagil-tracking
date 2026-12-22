"""Guard corrections when the motion estimate is close to an unsurveyed map point."""
import json
from concurrent.futures import ProcessPoolExecutor
from scipy.spatial import cKDTree
import numpy as np
from survey_gap.run import load_models
from survey_gap.survey import zone_of
from signal_match.align import likelihood
from .prepare import HERE,ROOT,geo,YEARS,VAL,observations,load,checksum,verify,xy
from .model import atlas,candidates,shown,NAMES
from .validate import path,source,mode,success
from paired.score import evaluate,tables


def allow(motion,catalog,available):
    if not len(available):return np.zeros(len(motion),bool)
    full = set(map(tuple,catalog))
    surveyed = set(map(tuple,available))
    if not surveyed.issubset(full):raise ValueError('Wrong map')
    out = np.zeros(len(motion),bool)
    for f in np.unique(catalog[:,2]):
        rows = np.isfinite(motion).all(1)&(motion[:,2]==f)
        if not rows.any():continue
        current = motion[rows,:2]
        have = [r[:2] for r in surveyed if r[2]==f]
        missing = [r[:2] for r in full-surveyed if r[2]==f]
        if not have:continue
        if not missing:out[rows]=True
        else:
            a = cKDTree(have).query(current)[0]
            b = cKDTree(missing).query(current)[0]
            out[rows] = a+10. < b
    return out


def predict(d,obs,model,catalog,index):
    pts,p = likelihood(model,obs)
    z,_ = candidates(d,pts,p,index)
    local = z[:,NAMES.index('local')]
    ok = allow(d['prior'],catalog,pts)
    base = d['prior'][:,0]+1j*d['prior'][:,1]
    return shown(d,local),shown(d,np.where(ok,local,base)),ok


def one(year):
    meta = json.loads((ROOT/'survey_gap/training.json').read_text())['models'][year]
    models,layout = load_models(year,meta)
    index = atlas(geo(year)[0])
    full = models['full'][1]
    rows = []
    for i in range(VAL[year]):
        job = year,'validation',i
        d = mode(load(path(job)),'field')
        obs = observations(job,d['t'])['combined']
        cases = [predict(d,obs,models[k],full,index) for k in ('full','strict0','strict1','strict2','strict3')]
        # Only now apply the current evaluation position and the withheld region.
        with np.load(source(job),allow_pickle=False) as f:y=f['POSI']
        def grade(p):return evaluate(d['t'],p,y,d['origin'])
        region = zone_of(xy(y[1:],d['origin']),layout)
        j = d['t'].searchsorted(y[1:,0],side='right')-1
        assert np.all(j>=0)
        assert np.array_equal(cases[0][0],cases[0][1],equal_nan=True)
        rows.append((region,grade(d['prior']),grade(cases[0][0]),
                     np.stack([grade(a) for a,b,c in cases[1:]],1),
                     np.stack([grade(b) for a,b,c in cases[1:]],1),
                     np.column_stack([c[j] for a,b,c in cases[1:]])))
    print('Covered',year,len(rows),flush=True)
    return rows


def summarize(rows):
    zone,prior,full,raw,safe,ok = [np.concatenate(q) for q in zip(*rows)]
    j = np.arange(len(zone))
    def score(x):
        a = success(prior)
        b = success(x)
        return dict(**tables(x),gain=int((b&~a).sum()),loss=int((a&~b).sum()))
    result = dict(records=len(rows),prior=score(prior),full=score(full),
                  missing_raw=score(raw[j,zone]),missing_guard=score(safe[j,zone]),
                  enabled_in_gap=int(ok[j,zone].sum()),models=[])
    for i in range(4):
        result['models'].append(dict(raw=score(raw[:,i]),guarded=score(safe[:,i]),
                                     enabled=int(ok[:,i].sum())))
    return result


def signature():
    return {k:checksum(ROOT/k) for k in ('motion_bank/COVERAGE.md','motion_bank/coverage.py',
             'motion_bank/model.py','survey_gap/training.json','survey_gap/validation.json',
             'survey_gap/run.py')}


if __name__=='__main__':
    verify(HERE/'coverage_lock.json',signature())
    with ProcessPoolExecutor(max_workers=2) as pool:
        grouped = dict(zip(YEARS,pool.map(one,YEARS),strict=True))
    total = summarize([r for group in grouped.values() for r in group])
    assert total['prior']['pass5']==446 and total['prior']['references']==691
    print([(k,total[k]['pass5'],total[k]['p90_m'],total[k]['loss'])
           for k in ('prior','full','missing_raw','missing_guard')])
    verify(HERE/'coverage.json',dict(all=total,years={yr:summarize(r) for yr,r in grouped.items()}))
