"""Compare magnetic matching, turns alone and an extra floor-plan check."""
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
from threadpoolctl import threadpool_limits
from uah_trial import plan
from outage import replay
from . import assessment, fusion, prepare, predict
from .prepare import sv,HERE


def version():
    return {k:sv.train.digest(HERE/k) for k in ('run.py','fusion.py','assessment.py',
                'fit.json','../uah_trial/plan.py','../outage/transition.json')}


def worker(i):
    with threadpool_limits(limits=1):
        cv2.setNumThreads(1)
        a,d = prepare.load(i),predict.load(i)
        with sv.data() as z:
            diagram = plan.build(z,a['origin'])
        penalty = {k:fusion.costs(diagram,d[k+'_z'],d[k+'_p'],a['none'][:,2],a['velocity'])
                   for k in predict.KINDS}
        out = {}
        for mode in replay.MODES:
            arr = dict(prior=a[mode])
            for name,kind,enabled in [('shape','shape',True),('field','field',False),('plan','field',True)]:
                args = [a[mode],a[mode+'_age'],a['velocity'],d[kind+'_z'],d[kind+'_p'],
                        penalty[kind] if enabled else np.zeros_like(penalty[kind])]
                view = fusion.render(*args)
                cut = len(view)//3
                np.testing.assert_array_equal(view[:cut],fusion.render(*(v[:cut] for v in args)))
                arr[name] = view
            out[mode] = arr
        return out


def main():
    src = version()
    with ProcessPoolExecutor(max_workers=4) as pool:
        outputs = dict(zip(prepare.ALL,pool.map(worker,prepare.ALL),strict=True))
    result = {}
    for group in ('development','regression'):
        labels = assessment.labels(group)
        a = {i:prepare.load(i) for i in labels}
        d = {i:predict.load(i) for i in labels}
        matches = {k:assessment.retrieval_table([assessment.retrieval(row,a[i],d[i],k)
                   for i,row in labels.items()]) for k in predict.KINDS}
        print(group,matches)
        reports = {mode:assessment.checked(group,mode,[(row,outputs[i][mode],a[i][mode+'_age'])
                   for i,row in labels.items()]) for mode in replay.MODES}
        result[group] = dict(retrieval=matches,modes=reports)
    if version()!=src:
        raise ValueError('Recompute experiment')
    sv.train.dump(HERE/'results.json',dict(source=src,**result))


if __name__=='__main__':
    main()
