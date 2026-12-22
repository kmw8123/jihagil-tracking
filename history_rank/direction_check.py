"""Repeat the original comparisons, changing only the display filter."""
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits
from . import direction, evaluate as e, smoothing
from .survey import code, dump, jsonfile, HERE


def version():
    return code('history_rank/stability.json', 'history_rank/DIRECTION.md',
                'history_rank/smoothing.py', 'history_rank/direction.py',
                'history_rank/direction_check.py', 'history_rank/estimator.py')


def run(mode):
    with threadpool_limits(limits=1):
        model = e.train.load()
        files = e.infer.frozen()
        predictions = []
        for site, i, a, view in e.diagnose.inputs(mode, files):
            v = a['v']
            targets = e.est.rank(model, a['s'], view, v, a['z'], a['score'], mode != 'phone')
            views = {'baseline': view, 'baseline_filtered': direction.render(view, v)}
            for name in (e.MAIN[mode], 'low'):
                result, _ = e.est.adjust(a['s'], view, v, *targets, *e.CASES[name])
                views[name] = result
                views[name+'_filtered'] = direction.render(result, v)
            predictions.append((site, i, a['t'], a['origin'], views))
        return predictions


def main():
    src = version()
    metrics = jsonfile(HERE/'metrics.json')
    if (metrics['source'] != e.version() or
            jsonfile(HERE/'stability.json')['source'] != smoothing.version()):
        raise ValueError('Check the earlier experiments')
    files = e.infer.frozen()
    with ProcessPoolExecutor(max_workers=3) as pool:
        runs = dict(zip(e.MAIN, pool.map(run, e.MAIN), strict=True))
    results = {k: smoothing.score(k, v, metrics['modes'][k]) for k, v in runs.items()}
    if src != version() or files != e.infer.frozen():
        raise ValueError('Replay changed')
    dump(HERE/'direction.json', dict(source=src, modes=results))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
