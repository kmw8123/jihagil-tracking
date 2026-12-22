"""Read frozen estimates. Load real reference times only after every path is fixed."""
from pathlib import Path
import json
import numpy as np
from route_vote.audit import clock,source
from signal_match.score import success
from paired.score import tables
from gap_control.prepare import (jobs,cache,load,score,package,paired,verify,checksum,
                                 ROOT,display,delay,MODES)
from .model import positions,KEYS

HERE = Path(__file__).resolve().parent


def paths(d):
    adjusted,meta = positions(d)
    shown = dict(prior=d['view'])
    for key,z in adjusted.items():
        if key=='prior':
            continue
        view = delay(d,display(d,z))
        np.testing.assert_array_equal(view[:,2],d['view'][:,2])
        shown[key] = view
    return adjusted,shown,meta


def diagnose(d,y,targets,shown,meta):
    j,truth = clock(d,y)
    # The displayed level is shared across variants, including this pre-display
    # horizontal audit, to avoid credit for timing the floor change differently.
    ok = shown['prior'][j,2]==y[1:,3]
    change = np.diff(y[:,3])!=0
    fresh = d['radio']
    last = np.maximum.accumulate(np.where(fresh,np.arange(len(fresh)),-1))
    age = np.where(last>=meta['start'],.5*(np.arange(len(last))-last),np.inf)[j]
    cumulative = np.cumsum(d['active'])
    length = np.cumsum(abs(d['active']))
    motion = np.diff(np.r_[0j,cumulative[j]])
    actual = np.diff(np.r_[d['ref'].item(),truth])
    distance = np.diff(np.r_[0.,length[j]])
    straight = ~change&(abs(actual)>=5.)&(abs(motion)>=.7*distance)&(distance>=5.)
    bearing_error = np.angle(actual*motion.conj())
    disagreement = abs(bearing_error)>np.pi/6.
    reliable = meta['quality'][j]>=.10
    masks = dict(all=np.ones(len(j),bool),change=change,same=~change,
              current_radio=fresh[j],after_radio=(age>0.)&(age<=8.),
              older_radio=np.isfinite(age)&(age>8.),no_prior_radio=~np.isfinite(age),
              field_only=~fresh[j]&d['mag'][j],no_signal=~fresh[j]&~d['mag'][j],
              low_support=~reliable,high_support=reliable,eligible=meta['can_update'][j],
              straight_agree=straight&~disagreement,straight_skew=straight&disagreement)
    raw = {k:np.c_[abs(z[j]-truth),ok,change] for k,z in targets.items()}
    return raw,masks


def one(job):
    if job not in jobs():
        raise ValueError('Development only')
    outputs = {}
    for mode in MODES:
        d = load(cache(job,mode))
        z,view,m = paths(d)
        # Labels are available to diagnostic functions only.
        with np.load(source(job),allow_pickle=False) as f:
            y = f['POSI']
        outputs[mode] = score(job,d,view),diagnose(d,y,z,view,m)
    return outputs


def audit(rows):
    raw = {k:np.vstack([sample[1][0][k] for sample in rows]) for k in KEYS}
    displayed = {k:np.vstack([sample[0][0][2][k] for sample in rows]) for k in KEYS}
    masks = {k:np.concatenate([r[1][1][k] for r in rows]) for k in rows[0][1][1]}
    result = {}
    for key in KEYS:
        raw_good = success(raw[key])
        old = success(raw['prior'])
        screen = success(displayed[key])
        result[key] = dict(**tables(raw[key]),target_gain=int((raw_good&~old).sum()),
            target_loss=int((~raw_good&old).sum()),
            display_lost=int((~screen&raw_good).sum()),
            display_gained=int((screen&~raw_good).sum()))
    groups = {}
    for name,b in masks.items():
        if not b.any():
            continue
        baseline = raw['prior'][b]
        wrong = baseline[:,0]>5.
        group = dict(n=int(b.sum()),floor_miss=int((baseline[:,1]==0).sum()),
                     horizontal_only=int((wrong&(baseline[:,1]==1)).sum()),
                     over15m=int((baseline[:,0]>15.).sum()))
        group['counts'] = {k:dict(target=int(success(raw[k][b]).sum()),
                                    displayed=int(success(displayed[k][b]).sum())) for k in KEYS}
        groups[name] = group
    return result,groups


def summarize(rows):
    ref = json.loads((ROOT/'gap_control/base.json').read_text('utf8'))
    out = {}
    for mode in MODES:
        subset = [r[mode] for r in rows]
        processed = [e for e,_ in subset]
        stats = package(processed)
        stats['routes'] = paired(processed)
        stats['targets'],stats['groups'] = audit(subset)
        old = 'prior' if mode=='full' else mode
        for yr,s in stats['scores'].items():
            for k in ('pass5','pass3','p90_m','floor_count','wrong_xy_only','changes_joint'):
                assert s['prior'][k]==ref['scores'][yr][old][k]
        for k,s in stats['scores']['all'].items():
            t = stats['targets'][k]
            print(mode,k,'target',t['pass5'],t['pass3'],t['p90_m'],'view',s['pass5'],
                  s['pass3'],s['p90_m'],stats['motion'][k]['ratio'],flush=True)
        out[mode] = dict(scores=stats['scores'],routes=stats['routes'],motion=stats['motion'],
                         targets=stats['targets'],groups=stats['groups'])
    return out


def lock():
    return {n:checksum(ROOT/n) for n in ('gap_recovery/model.py','gap_recovery/run.py',
            'gap_control/prepare.py','gap_control/base_lock.json','gap_control/base.json',
            'signal_path/prepare.py','signal_path/sequence.py','walking_signal/validate.py',
            'corridor_bank/controller.py','route_vote/audit.py','paired/score.py')}


if __name__=='__main__':
    verify(HERE/'validation_lock.json',lock())
    rows = []
    for i,job in enumerate(jobs()):
        rows.append(one(job))
        if i%8==0:print('walk',i+1,flush=True)
    verify(HERE/'validation.json',summarize(rows))
