"""Validate on fixed trajectories after completing all proposal scores."""
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from gap_control.prepare import score,package,paired
from gap_control.adaptive import replay
from gap_control.online import frames
from .predict import jobs,cache,output,MODES,HERE,ROOT,save,load,checksum,verify,lock as predict_lock
from .bank import proposals,KEYS


def trial(job,mode,tag='screen'):
    if tag not in ('screen','alternative','early','final'):raise ValueError('Invalid bank')
    path=output(job,mode)
    return path.with_name(path.stem+'-'+tag+'.npz')


def evaluate(job,mode,d,targets,tag):
    prior=load(frames(job,mode))['selective']
    views={'prior':prior}
    for name,z in targets.items():
        view,wait=replay(dict(d,z=z),'selective')
        np.testing.assert_array_equal(view[:,2],prior[:,2])
        views[name]=view
    save(trial(job,mode,tag),**views)
    return score(job,d,views)


def one(job):
    out={}
    for mode in MODES:
        d=load(cache(job,mode))
        q=load(output(job,mode))
        targets=proposals(d,q)
        out[mode]=evaluate(job,mode,d,{k:targets[k] for k in KEYS},'screen')
    return out


def summarize(rows):
    ref=json.loads((ROOT/'gap_control/online.json').read_text('utf8'))
    results={}
    for mode in MODES:
        data=[row[mode] for row in rows]
        r=package(data)
        r['routes']=paired(data)
        for yr,sc in r['scores'].items():
            prev=ref[mode]['scores'][yr]['selective']
            for key in ('pass5','pass3','changes_joint','floor_count','median_m','p90_m','wrong_xy_only','missing'):
                if sc['prior'][key]!=prev[key]:raise ValueError('Baseline mismatch')
        for k,s in r['scores']['all'].items():
            print(mode,k,*[s[a] for a in ('pass5','pass3','changes_joint','gain','loss','p90_m')],
                  r['motion'][k]['ratio'],r['motion'][k]['reverse_pct'],flush=True)
        results[mode]=r
    return results


def lock():
    return {n:checksum(ROOT/n) for n in ('route_lattice/bank.py','route_lattice/validate.py',
        'route_lattice/predict_lock.json','route_lattice/prediction.json','route_lattice/SCREEN.md',
        'gap_control/adaptive.py','gap_control/online.json','walking_signal/validate.py')}


if __name__=='__main__':
    verify(HERE/'predict_lock.json',predict_lock())
    verify(HERE/'validation_lock.json',lock())
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(one,jobs()))
    verify(HERE/'validation.json',summarize(rows))
