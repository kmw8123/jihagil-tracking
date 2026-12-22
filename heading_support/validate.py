"""Three paired development replays. No coordinates are persisted."""
import json
import numpy as np
from gap_control.prepare import (MODES,jobs,load,cache,score,package,paired,verify,checksum,
                                 ROOT,source)
from gap_control.online import frames
from gap_control.adaptive import replay
from route_vote.audit import clock
from .model import evidence,adjust
from .fit import HERE,lock
from .guard import targets


def chords(d,y,moves):
    idx,truth = clock(d,y)
    ref = np.diff(np.r_[d['ref'].item(),truth])
    est = {k:np.diff(np.r_[0j,np.cumsum(v)[idx]]) for k,v in moves.items()}
    valid = (np.diff(y[:,3])==0)&(abs(ref)>=4.)&(abs(est['prior'])>=3.)
    return {k:np.c_[abs(z-ref),np.abs(np.rad2deg(np.angle(z*ref.conj()))),
                    abs(abs(z)-abs(ref))][valid] for k,z in est.items()}


def one(job,beta):
    if job not in jobs() or job[1]!='validation':raise ValueError('Development only')
    result = {}
    for mode in MODES:
        d = load(cache(job,mode))
        level = np.where(np.isfinite(d['prior']).all(1),d['prior'][:,2],np.nan)
        v = d['active']
        x = evidence(d['pts'],d['p'],level,v,d['take'])
        moves = adjust(v,x,beta)
        views = dict(prior=load(frames(job,mode))['selective'])
        projected = targets(d,level,moves['joint'])
        active = dict(**moves,projection=v,guard=moves['joint'])
        counts = {}
        for key,vel in active.items():
            z = projected.get(key,d['z'])
            views[key],_ = replay(dict(d,active=vel,z=z),'selective')
            counts[key] = int((abs(z-d['z'])>1.e-6).sum())
        result[mode] = d,views,counts,dict(prior=v,**moves)
    # Labels opened only after predicting every frame and every mode.
    with np.load(source(job),allow_pickle=False) as f:y=f['POSI']
    return {k:(score(job,d,views),counts,chords(d,y,moves))
            for k,(d,views,counts,moves) in result.items()}


def movement(rows):
    report = {}
    for key in rows[0]:
        error,angle,dist = np.vstack([r[key] for r in rows]).T
        report[key] = dict(n=len(error),median_m=round(float(np.median(error)),4),
            p90_m=round(float(np.quantile(error,.9)),4),within_5m=int((error<=5.).sum()),
            median_deg=round(float(np.median(angle)),4),median_length_error=round(float(np.median(dist)),4))
    return report


def summarize(rows):
    old = json.loads((ROOT/'gap_control/online.json').read_text('utf8'))
    out = {}
    for mode in MODES:
        records,counts,ch = zip(*(r[mode] for r in rows))
        data = package(list(records))
        data['routes'] = paired(list(records))
        data['target_edits'] = {k:sum(r[k] for r in counts) for k in counts[0]}
        data['chords'] = movement(ch)
        for yr,stats in data['scores'].items():
            for key in ('references','pass5','pass3','p90_m','median_m','floor_count',
                        'wrong_floor_only','wrong_xy_only','wrong_both','missing','changes_joint'):
                assert stats['prior'][key]==old[mode]['scores'][yr]['selective'][key],(mode,yr,key)
        for k,m in data['scores']['all'].items():
            print(mode,k,*[m[a] for a in ('pass5','pass3','gain','loss','p90_m')],
                  data['motion'][k]['ratio'],data['motion'][k]['reverse_pct'],flush=True)
        print(mode,data['chords'],flush=True)
        out[mode] = data
    return out


def signature():
    return {n:checksum(ROOT/n) for n in ('heading_support/validate.py','heading_support/guard.py',
        'heading_support/training.json','heading_support/training_lock.json',
        'gap_recovery/model.py','gap_control/prepare.py','gap_control/online.json',
        'gap_control/adaptive.py','gap_control/online_lock.json','walking_signal/view.py')}


def main():
    verify(HERE/'training_lock.json',lock())
    verify(HERE/'validation_lock.json',signature())
    beta = np.asarray(json.loads((HERE/'training.json').read_text('utf8'))['beta'])
    rows=[]
    for i,job in enumerate(jobs()):
        rows.append(one(job,beta))
        if i%6==0:print('record',i+1,flush=True)
    assert len(rows)==63
    verify(HERE/'validation.json',summarize(rows))


if __name__=='__main__':main()
