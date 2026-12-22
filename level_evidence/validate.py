"""Replay step_align unchanged, correct only its level, then recalculate estimates."""
import json
import numpy as np
from paired.score import evaluate, tables
from route_vote.follow import (observations, models, causal, likelihood, record, jobs,
                               apply_guard, load_config, isolated, tracks, inertial)
from signal_match.train import source
from signal_match.score import undirected, seq
from .fit import SITE, HERE, ROOT, load, signature, checksum, verify
from .model import evidence, predict, admissible, apply, KEYS


def configure():
    verify(HERE/'training_lock.json',signature())
    meta = json.loads((HERE/'training.json').read_text('utf8'))
    configs = {}
    for key in KEYS:
        path = HERE/(key+'.npz')
        if checksum(path) != meta[key]['sha256']:
            raise ValueError('Numerical weights changed')
        policy = meta[key]['all'][meta[key]['selected']]['policy']
        configs[key] = (load(path),policy)
    return meta['selected'],configs


def update(site, pressure, level, o, x, configs):
    if site != SITE or pressure:
        return {key:level.copy() for key in configs}
    features, p, valid = evidence(o,level,x)
    out = {}
    for key,(w,policy) in configs.items():
        if not policy[1]:
            out[key] = level.copy()
        else:
            score = predict(features[key],w)
            gate = admissible(level,p,valid,score)
            out[key] = apply(level,gate,valid,policy)
    return out


def replay(job,configs):
    if job not in jobs():
        raise ValueError('Validation only')
    d,_,_ = record(job)
    o = inertial(job,d)
    x,ok = observations(job,d['t'])['combined']
    cells,prob = likelihood(models(job[0])['align'], (causal(x,d['v'],'combined'),ok))
    q = dict(d, v=apply_guard(o,d['v'],*load_config()))
    base = tracks(q,dict(step_align=isolated(q,cells,prob)))['step_align']
    pred = dict(step_align=base)
    prior = d['prior'][:,2]
    np.testing.assert_array_equal(base[:,2],prior)
    for key,level in update(job[0],bool(d['pressure']),prior,o,x,configs).items():
        fixed = np.c_[base[:,:2],level]
        pred[key+'_fixed'] = fixed
        if np.array_equal(level,prior,equal_nan=True):
            pred[key+'_full'] = base
        else:
            alt = dict(q,prior=np.c_[d['prior'][:,:2],level])
            test = tracks(alt,dict(adapt=isolated(alt,cells,prob)))['adapt']
            np.testing.assert_array_equal(test[:,2],level)
            pred[key+'_full'] = test
    return d,pred


def score(job,configs):
    d,pred = replay(job,configs)
    # Only scoring can load validation reference times, floor labels or positions.
    with np.load(source(job),allow_pickle=False) as f:
        y = f['POSI']
    i = d['t'].searchsorted(y[1:,0],side='right')-1
    if (i<0).any() or (y[1:,0] - d['t'][i] > .501).any():
        raise ValueError('Marker time')
    change = np.diff(y[:,3]) != 0
    out = {}
    for key,z in pred.items():
        e = evaluate(d['t'],z,y,d['origin'])
        stuck = change & (z[i,2] == y[:-1,3])
        out[key] = np.c_[e,stuck,np.full(len(i),bool(d['pressure']))]
    switches = {k:int(np.count_nonzero(np.diff(z[:,2]))) for k,z in pred.items()}
    ticks = {k:int(np.count_nonzero(z[:,2] != pred['step_align'][:,2])) for k,z in pred.items()}
    return out,switches,ticks,(job[0],undirected(seq(y)))


def aggregate(rows):
    def groups(a):
        change = a[:,2] == 1
        absent = a[:,4] == 0
        return dict(all=np.ones(len(a),bool),change=change,stable=~change,
                    absent=absent,absent_change=absent&change,absent_stable=absent&~change,
                    pressure=~absent,pressure_change=~absent&change)
    base = np.vstack([r[0]['step_align'] for r in rows])
    result = {}
    for key in rows[0][0]:
        e = np.vstack([r[0][key] for r in rows])
        record = dict(switches=sum(r[1][key] for r in rows), ticks_edited=sum(r[2][key] for r in rows))
        for group,take in groups(base).items():
            old = base[take,1] == 1
            new = e[take,1] == 1
            orig = (base[take,0] <= 5.) & old
            curr = (e[take,0] <= 5.) & new
            record[group] = dict(**tables(e[take,:3]), previous_floor=int(e[take,3].sum()),
                                 recovered=int((~old&new).sum()), lost=int((old&~new).sum()),
                                 joint_gain=int((~orig&curr).sum()), joint_loss=int((orig&~curr).sum()))
        if key.endswith('_fixed'):
            np.testing.assert_array_equal(e[:,0],base[:,0])
        np.testing.assert_array_equal(e[e[:,4]==1],base[base[:,4]==1])
        result[key] = record
        a = record['all']
        c = record['absent_change']
        print(key,a['floor_count'],a['pass5'],a['pass3'],c['floor_count'],c['previous_floor'],
              record['switches'],record['ticks_edited'],flush=True)
    saved = json.loads((ROOT/'route_vote/follow.json').read_text('utf8'))['scores']['all']['step_align']
    for k in ('floor_count','pass5','pass3','wrong_both','wrong_floor_only','wrong_xy_only','median_m','p90_m'):
        assert result['step_align']['all'][k] == saved[k]
    return result


def lock():
    return {k:checksum(ROOT/k) for k in ('level_evidence/training_lock.json',
            'level_evidence/training.json','level_evidence/validate.py','route_vote/follow.py',
            'route_vote/follow.json','route_vote/follow_lock.json','route_vote/audit.py',
            'survey_align/validate.py','causal_audit/isolated.py','paired/score.py')}


def main():
    selected,configs = configure()
    verify(HERE/'validation_lock.json',lock())
    rows = []
    for i,job in enumerate(jobs()):
        rows.append(score(job,configs))
        if i%10 == 0:print('replay',i+1,flush=True)
    report = dict(records=len(rows),routes=len({r[3] for r in rows}), selected=selected,
                  scores=aggregate(rows))
    verify(HERE/'validation.json',report)


if __name__=='__main__':main()
