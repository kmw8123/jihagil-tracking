"""Post-hoc failures from the preceding magnetic model, no fitting."""
from types import SimpleNamespace
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from threadpoolctl import threadpool_limits
from field16 import assessment, prepare
from field16.prepare import sv
from match_guard import guard, predict
from tracking.train import xy
from uah_trial import compare
from outage.replay import ids
from . import HERE, observations, replay, vote, handoff, policy, stamps


def run(i):
    with threadpool_limits(limits=1):
        a, d = prepare.load(i), observations.load(i)
        v = a['velocity']
        raw = predict.dataset(i)
        index = guard.atlas(SimpleNamespace(z=raw['atlas'], floor=raw['floor']))
        candidates = vote.hypotheses(d, a['none'][:, 2], v, a['turn'])
        views = {}
        selected = policy.selected()
        for mode in ('full', 'sparse', 'none'):
            base = replay.controls(d, index, a[mode], a[mode+'_age'], v)
            base['chosen'] = handoff.render(selected, base['cross_guard'], a[mode+'_age'], v, candidates)
            views[mode] = base
        return views, candidates


def audit(label, views, candidates):
    _, _, t, origin, y = label
    k = t.searchsorted(y[1:, 0], side='right')-1
    if np.any((k < 0) | (y[1:, 0]-t[k] > .501)):
        raise ValueError('Invalid marker')
    x = xy(y[1:], origin)
    point = x[:, 0]+1j*x[:, 1]
    floor = (y[1:, 3] == views['prior'][k, 2])
    masks = {key: compare.success(compare.evaluate(t, display, y, origin))
             for key, display in views.items()}
    masks['same'] = floor
    for name in ('history', 'instant', 'ranked', 'temporal'):
        z, conf = candidates[name]
        close = (abs(z[k]-point[:, None]) <= 5.) & floor[:, None]
        masks[name] = ((conf[k] > 0.) & close).any(1)
        masks[name+'_strong'] = ((conf[k] > .175) & close).any(1)
    masks['any'] = masks['temporal'] | masks['ranked'] | masks['instant']
    return masks


def aggregate(rows):
    m = {k: np.concatenate([row[k] for row in rows]) for k in rows[0]}
    old, before, after = (m[k] for k in ('memory', 'cross_guard', 'chosen'))
    subsets = dict(all=np.ones(len(after), bool), previous_loss=old & ~before,
                   previous_gain=before & ~old, gained=~before & after, lost=before & ~after,
                   persistent=~before & ~after, failed=~after)
    return {k: dict(n=int(mask.sum()), **{key: int(val[mask].sum()) for key, val in m.items()})
            for k, mask in subsets.items()}


def main():
    src = stamps('breakdown.py regression.json development.json choice.json')
    output = {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        runs = dict(zip(prepare.ALL, pool.map(run, prepare.ALL), strict=True))
    for group in ('development', 'regression'):
        labels = assessment.labels(group)
        output[group] = {}
        for mode in ('full', 'sparse', 'none'):
            table = aggregate([audit(labels[i], runs[i][0][mode], runs[i][1]) for i in ids(group)])
            print(group, mode, table['previous_loss'], table['failed'], flush=True)
            output[group][mode] = table
    sv.train.dump(HERE/'breakdown.json', dict(source=src, **output))


if __name__ == '__main__':
    main()
