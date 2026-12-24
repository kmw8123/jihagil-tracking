"""Replay the approved carry development recordings with the frozen heading estimator."""
from collections import defaultdict
import numpy as np

from carry_cap.records import require
from carry_heading import training as tr
from . import checkpoints, report, sensors


def grade(w,field,models,prior):
    launch,heading,truth = tr.reference(w)
    require(launch is not None,'Missing launch')
    motion,quiet = sensors.checked(w,field,launch,models,prior)
    xy,_,_ = w.grid()
    z = xy[:,0]+1j*xy[:,1]
    row = dict(quiet=quiet)
    for name,hz in zip(tr.CLOCKS,(1,2),strict=True):
        points = z[::2//hz][launch*hz:]
        point = points-points[0]
        eligible = truth[name][1][launch*hz:]
        valid = np.isfinite(point[1:])
        n = len(valid)
        require(n>=5*hz and len(eligible)==n and np.all(valid[eligible]),'Incomplete alignment')
        vectors = {k:v[:n]*heading for k,v in motion[name].items()}
        require(all(len(v)==n and np.isfinite(v).all() for v in vectors.values()),'Incomplete predictions')
        errors = {k:abs(v.cumsum()-point[1:]) for k,v in vectors.items()}
        errors['still'] = abs(point[1:])
        simulation = checkpoints.all_errors(vectors['corrected'],point,eligible,hz)
        row[name] = dict(errors=errors,valid=valid,simulation=simulation)
    return row


def main():
    require(tr.WEIGHTS.is_file(),'Frozen model required')
    stamp = report.source()
    split,prior,trained = tr.fit()
    print('Frozen weights checked',flush=True)
    buckets = defaultdict(lambda:defaultdict(list))
    people = defaultdict(set)
    for i,(w,field) in enumerate(sensors.paired(),1):
        split.check(w,False)
        people[w.dataset].add(w.person)
        buckets[w.dataset][w.mode].append(grade(w,field,trained['models'],prior))
        if i%10==0:
            print('Compared',i,flush=True)
    g,p = report.aggregate(buckets)
    main = dict(source=stamp,groups=g,postlaunch_truth=False,
                people={k:len(v) for k,v in people.items()},macro=report.macro(g))
    diag = dict(source=stamp,groups=p,postlaunch_truth=True,macro=report.macro(p,True))
    report.verify(main,diag)
    tr.freeze(report.OUTPUT,main)
    tr.freeze(report.DIAGNOSTIC,diag)
    print('Coverage, controls and sources verified',flush=True)


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        main()
