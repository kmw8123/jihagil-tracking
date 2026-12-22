"""Separate retrieval, pooling and prior errors on already scored checkpoints."""
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits
from field16 import prepare, assessment
from tracking.train import xy
from uah_trial import compare
from . import HERE, sv, stamps, evaluate, options, select


def version():
    return stamps('losses.py choice.json regression.json development.json')


def simulation(i):
    with threadpool_limits(limits=1):
        a = prepare.load(i)
        screens, hits = evaluate.produce(i)
        groups = options.matches({k: hits[k] for k in ('memory', 'cross')},
                                 a['none'][:, 2], a['velocity'])
        return screens, hits, groups


def record(label, run, mode):
    (route, phone, t, origin, y), (screens, hits, groups) = label, run
    views = screens[mode][0]
    k = t.searchsorted(y[1:, 0], side='right')-1
    if k.min() < 0 or (y[1:, 0]-t[k] > .501).any():
        raise ValueError('Missing marker input')
    point = xy(y[1:], origin)
    truth = point[:, 0]+1j*point[:, 1]
    same = views['prior'][k, 2] == y[1:, 3]
    data = dict(route=route+np.zeros(len(k)), phone=phone+np.zeros(len(k)),
                floor=same, changed=np.diff(y[:, 3]) != 0)
    for name in ('prior', 'memory', 'cross', 'cross_guard', 'double', 'transfer'):
        error = compare.evaluate(t, views[name], y, origin)
        data[name] = compare.success(error)
        data[name+'_m'] = error[:, 0]
    previous = np.r_[True, data['cross_guard'][:-1]]
    data['prior_hit'] = previous
    for name in ('memory', 'cross'):
        loc, w = groups[name]
        z, p = hits[name]
        inside = ((abs(z[k]-truth[:, None]) <= 5.) & (p[k] > 0.)).any(1)
        data[name+'_available'] = (p[k] > 0.).any(1)
        data[name+'_any'] = inside & same
        data[name+'_strong'] = w[k] > .12
        data[name+'_anchor'] = (abs(loc[k]-truth) <= 5.) & same & (w[k] > .12)
    return data


def summarize(arr):
    d = {k: np.concatenate([row[k] for row in arr]) for k in arr[0]}
    supported = d['cross_any']
    right = d['cross_anchor']
    out = {}
    for key, keep in [('loss', d['memory'] & ~d['cross_guard']),
                      ('gain', ~d['memory'] & d['cross_guard']),
                      ('miss', ~d['cross_guard']), ('all', np.ones_like(right))]:
        def count(m):
            return int((m & keep).sum())
        # A candidate can come from older frames, so test current top-32
        # and pooled location independently. Never assign causal attribution.
        stats = dict(n=int(keep.sum()), wrong_floor=count(~d['floor']),
                     any32_and_anchor=count(supported & right),
                     any32_only=count(supported & ~right), anchor_only=count(~supported & right),
                     neither=count(~supported & ~right), none_active=count(~d['cross_available']),
                     previous_hit=count(d['prior_hit']), changed=count(d['changed']))
        for k in ('prior', 'cross', 'cross_guard', 'memory', 'double', 'transfer',
                  'memory_any', 'memory_anchor', 'cross_strong', 'cross_anchor', 'cross_any'):
            stats[k] = count(d[k])
        for k in ('prior', 'memory', 'cross_guard'):
            stats[k+'_median_m'] = round(float(np.median(d[k+'_m'][keep])), 3) if keep.any() else None
        for k in ('route', 'phone'):
            stats[k] = {str(int(v)): count(d[k] == v) for v in np.unique(d[k])}
        out[key] = stats
    return out


def main():
    src = version()
    if select.checked() != 'cross_guard':
        raise ValueError('Different development selection')
    out = {}
    for name in ['development', 'regression']:
        doc = sv.train.jsonfile(HERE/(name+'.json'))
        labels = assessment.labels(name)
        with ProcessPoolExecutor(max_workers=3) as pool:
            runs = list(pool.map(simulation, labels))
        out[name] = {}
        for mode in ('full', 'sparse', 'none'):
            stats = summarize([record(lab, run, mode)
                               for lab, run in zip(labels.values(), runs, strict=True)])
            compared = doc['modes'][mode]['vs_memory']['cross_guard']['all']
            if any(stats[k]['n'] != compared[k] for k in ('gain', 'loss')):
                raise ValueError('Changed test population')
            out[name][mode] = stats
            print(name, mode, stats['loss'], flush=True)
    if src != version():
        raise ValueError('Changed sources')
    sv.train.dump(HERE/'losses.json', dict(source=src, **out))


if __name__ == '__main__':
    main()
