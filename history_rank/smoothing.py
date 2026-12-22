"""Exploratory stability evaluation on previously used development traces."""
from collections import defaultdict, Counter
import numpy as np
from threadpoolctl import threadpool_limits
from . import evaluate as e, smooth
from .survey import code, dump, jsonfile, HERE


def version():
    return code('history_rank/metrics.json', 'history_rank/SMOOTH.md', 'history_rank/smooth.py',
                'history_rank/smoothing.py', 'history_rank/estimator.py')


def run(model, mode, files):
    forecasts = []
    for site, i, a, view in e.diagnose.inputs(mode, files):
        v = a['v']
        targets = e.est.rank(model, a['s'], view, v, a['z'], a['score'], mode != 'phone')
        views = {'baseline': view, 'baseline_filtered': smooth.render(view, v)}
        for name in (e.MAIN[mode], 'low'):
            result, _ = e.est.adjust(a['s'], view, v, *targets, *e.CASES[name])
            views[name] = result
            views[name+'_filtered'] = smooth.render(result, v)
        forecasts.append((site, i, a['t'], a['origin'], views))
    return forecasts


def score(mode, runs, control):
    groups, ids = [], {}
    data, motion = defaultdict(list), defaultdict(Counter)
    for site, i, t, origin, views in runs:
        y = e.ev.truth(site, i)
        key = e.ev.points(y)
        groups.extend([ids.setdefault((site, min(key, key[::-1])), len(ids))]*(len(y)-1))
        for name, view in views.items():
            motion[name].update(e.ev.motion(views['baseline'], view))
            data[name].append(e.ev.evaluate(t, view, y, origin))
    values = {k: np.vstack(a) for k, a in data.items()}
    metrics = {k: e.ev.tables(a) for k, a in values.items()}
    base = values['baseline']
    rank = e.MAIN[mode]
    if len(ids) != control['routes'] or len(runs) != control['walks']:
        raise ValueError('Lost samples')
    for k in ('baseline', rank, 'low'):
        if metrics[k] != control['scores'][k] or any(
                v != control['motion'][k][name] for name, v in motion[k].items()):
            raise ValueError('Display replay changed')
    groups = np.asarray(groups)
    paired = {k: e.ev.paired(base, x, groups) for k, x in values.items()}
    filtered = rank+'_filtered'
    comparable = e.ev.paired(values['baseline_filtered'], values[filtered], groups)
    for k, m in metrics.items():
        print(mode, k, m['pass3'], m['pass5'], m['changes_joint'], motion[k]['reverse'],
              motion[k]['reverse_2s'], m['p90_m'], flush=True)
    return dict(primary=filtered, walks=len(runs), routes=len(ids), scores=metrics,
                paired=paired, motion=motion, ranking_after_filter=comparable)


def main():
    src = version()
    metrics = jsonfile(HERE/'metrics.json')
    if metrics['source'] != e.version():
        raise ValueError('Check the first experiment')
    model = e.train.load()
    files = e.infer.frozen()
    runs = {k: run(model, k, files) for k in e.MAIN}
    results = {k: score(k, v, metrics['modes'][k]) for k, v in runs.items()}
    if src != version() or files != e.infer.frozen():
        raise ValueError('Replay changed')
    dump(HERE/'stability.json', dict(source=src, modes=results))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
