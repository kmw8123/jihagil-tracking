"""Feed one half-second observation at a time and compare to the frozen batch display."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits
import numpy as np
from . import stream, evaluate as e
from .survey import code, dump, jsonfile, HERE


def version():
    return code('history_rank/metrics.json', 'history_rank/estimator.py',
                'history_rank/live_check.py', 'history_rank/stream.py', 'history_rank/fit.json')


def worker(job):
    mode, s, view, v, z, q = job
    with threadpool_limits(limits=1):
        if not hasattr(worker, 'model'):
            worker.model = e.train.load()
        model = worker.model
        target = e.est.rank(model, s, view, v, z, q, mode != 'phone')
        batch, requests = e.est.adjust(s, view, v, *target, *e.CASES[e.MAIN[mode]])
        tracker = stream.Tracker(model, mode)
        out = view.copy()
        for i, row in enumerate(s):
            pair = None if i%2 else (z[i//2], q[i//2])
            out[i] = tracker.update(row, view[i], v[i], pair)
            if len(tracker.history) > 26 or len(tracker.grid) > 13:
                raise ValueError('Exceeded memory limit')
        peak = float(np.nanmax(abs(e.est.coord(out)-e.est.coord(batch))))
        if (peak > 1.e-5 or tracker.active != requests or
                not np.array_equal(np.isfinite(batch), np.isfinite(out))):
            raise ValueError(('Stream mismatch', mode, peak, requests, tracker.active))
        stats = e.ev.motion(view, out)
        stats['requests'] += requests
        return mode, stats, peak


def main():
    src = version()
    ref = jsonfile(HERE/'metrics.json')
    if ref['source'] != e.version():
        raise ValueError('Stale batch')
    files = e.infer.frozen()
    counts = {m: Counter() for m in e.MAIN}
    walks, peak = Counter(), Counter()
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = []
        for mode in e.MAIN:
            for site, i, a, view in e.diagnose.inputs(mode, files):
                work = (mode, a['s'], view, a['v'], a['z'], a['score'])
                jobs.append(pool.submit(worker, work))
        for j, future in enumerate(jobs):
            mode, stats, error = future.result()
            counts[mode].update(stats)
            walks[mode] += 1
            peak[mode] = max(error, peak[mode])
            if (j+1)%15 == 0:
                print('Streamed', j+1, '/', len(jobs), flush=True)
    report = {}
    for mode, name in e.MAIN.items():
        meta = ref['modes'][mode]
        if counts[mode] != meta['motion'][name] or walks[mode] != meta['walks']:
            raise ValueError('Replay differs from batch')
        report[mode] = dict(walks=walks[mode], motion=counts[mode], peak_m=peak[mode])
    if version() != src or files != e.infer.frozen():
        raise ValueError('Replay changed')
    dump(HERE/'live.json', dict(source=src, modes=report))
    print(report)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
