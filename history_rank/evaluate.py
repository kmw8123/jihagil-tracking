"""Paired development replay. Finish every display before opening any query marker."""
from collections import Counter, defaultdict
from time import perf_counter
from threadpoolctl import threadpool_limits
import numpy as np
from . import diagnose, estimator as est, train
from .survey import code, HERE, dump, jsonfile
from .diagnose import infer, ev, combined

CASES = {'low': (.04, True), 'regular': (.12, True),
         'strict': (.22, True), 'immediate': (.04, False)}
MAIN = dict(research='strict', phone='regular', external='regular')


def version():
    return code('history_rank/fit.json', 'history_rank/evaluate.py',
                'history_rank/diagnose.py', 'route_transfer/combined.json',
                'route_transfer/evaluate.py', 'recorder_channels/evaluate.py', 'paired/score.py')


def play(model, a, view, radio):
    s, v, z, q = (a[k] for k in ('s', 'v', 'z', 'score'))
    ts = perf_counter()
    targets = est.rank(model, s, view, v, z, q, radio)
    views = {'baseline': (view, 0)}
    for key, args in CASES.items():
        views[key] = est.adjust(s, view, v, *targets, *args)
    seconds = perf_counter()-ts
    # Re-run independent cuts of both phases of the grid clock, not selected by labels.
    for n in (len(v)//2, len(v)//2+1):
        k = (n+1)//2
        small = est.rank(model, s[:n], view[:n], v[:n], z[:k], q[:k], radio)
        for left, right in zip(targets, small, strict=True):
            np.testing.assert_array_equal(left[:n], right)
        for key, args in CASES.items():
            out, _ = est.adjust(s[:n], view[:n], v[:n], *small, *args)
            np.testing.assert_array_equal(out, views[key][0][:n])
    return views, seconds


def forecast(model, mode, files):
    rows = []
    seconds = 0.
    for site, i, a, view in diagnose.inputs(mode, files):
        views, elapsed = play(model, a, view, mode != 'phone')
        seconds += elapsed
        rows.append((site, i, a['t'], a['origin'], views))
    print(mode, 'replayed', len(rows), 'walks, batch seconds', round(seconds, 3), flush=True)
    return rows


def score(mode, predictions, control):
    pairs = defaultdict(list)
    ids, groups = {}, []
    sites = []
    subsets = defaultdict(list)
    stats = defaultdict(Counter)
    for site, i, t, origin, views in predictions:
        ref = ev.truth(site, i)
        points = ev.points(ref)
        groups.extend([ids.setdefault((site, min(points, points[::-1])), len(ids))]*(len(ref)-1))
        sites.extend([site]*(len(ref)-1))
        multi = (np.diff(ref[:, 3]) != 0).any()
        subsets['multi_level'].append(np.full(len(ref)-1, multi))
        subsets['single_level'].append(np.full(len(ref)-1, not multi))
        subsets['change'].append(np.diff(ref[:, 3]) != 0)
        base = views['baseline'][0]
        for name, (screen, active) in views.items():
            stats[name].update(ev.motion(base, screen))
            stats[name]['requests'] += active
            pairs[name].append(ev.evaluate(t, screen, ref, origin))
    result = ev.summary(pairs, groups, subsets, sites, stats)
    base = result['scores']['baseline']
    if (base != control['scores'] or len(predictions) != control['counts']['walks'] or
        len(ids) != control['counts']['routes'] or any(
            x[k] != base[k] for x in result['scores'].values() for k in ('floor_count','missing'))):
        raise ValueError('Control changed')
    result.update(primary=MAIN[mode], walks=len(predictions), cuts=len(predictions)*2)
    for name, value in result['scores'].items():
        print(mode, name, value['pass3'], value['pass5'], value['changes_joint'],
              stats[name]['reverse_2s'], result['paired'][name]['5'], flush=True)
    return result


def main():
    src = version()
    ref = jsonfile(combined.HERE/'combined.json')
    if combined.version() != ref['source']:
        raise ValueError('Upstream sources changed')
    model = train.load()
    files = infer.frozen()
    runs = {mode: forecast(model, mode, files) for mode in diagnose.MODES}
    result = {mode: score(mode, runs[mode], ref['modes'][mode]) for mode in diagnose.MODES}
    if src != version() or files != infer.frozen():
        raise ValueError('Replay inputs changed')
    dump(HERE/'metrics.json', dict(source=src, modes=result))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
