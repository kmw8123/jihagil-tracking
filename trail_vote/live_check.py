"""Replay one update per half second for all four previously evaluated logs."""
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
from time import perf_counter_ns
import numpy as np
from threadpoolctl import threadpool_limits
from field16 import memory, assessment, prepare, predict as old
from field16.prepare import sv, cache
from match_guard import guard, options, predict
from . import HERE, stamps, fit, policy, online, observations, replay, vote, handoff

MODES = ('full', 'none')
NAMES = ('cross_guard', 'memory', *vote.NAMES, *handoff.MODES)


def version():
    return stamps('live_check.py online.py regression.json choice.json')


def worker(i):
    with threadpool_limits(limits=1):
        a, d = prepare.load(i), predict.dataset(i)
        index = guard.atlas(SimpleNamespace(z=d['atlas'], floor=d['floor']))
        raw = old.load(i)
        loc = options.candidates(d)
        loc['memory'] = raw['field_z'], raw['field_p']
        streams = {}
        for kind in observations.BRANCHES:
            z, p = loc[kind]
            streams[kind] = memory.clusters(z, p, np.zeros_like(p))
        n = len(a['t'])
        result = {}
        baseline = replay.generate(i)
        for mode in MODES:
            state = online.Stream(fit.load(), index)
            times = np.empty(n)
            actual = {k: np.empty_like(a[mode]) for k in NAMES}
            for j in range(n):
                peaks = {k: (x[j], w[j]) for k, (x, w) in streams.items()}
                begin = perf_counter_ns()
                step = state.tick(a[mode][j], a[mode+'_age'][j], a['velocity'][j], a['turn'][j], peaks)
                times[j] = (perf_counter_ns()-begin)/1.e6
                for k, row in step.items():
                    actual[k][j] = row
            gaps = {}
            for k, value in actual.items():
                ref = baseline[mode][0][k]
                np.testing.assert_array_equal(value[:, 2], ref[:, 2])
                e = np.linalg.norm(value[:, :2]-ref[:, :2], axis=1)
                gaps[k] = float(e.max()), int((e > .001).sum())
            print(i, mode, n, max(g[0] for g in gaps.values()), flush=True)
            actual['prior'] = a[mode]
            result[mode] = (actual, a[mode+'_age'], gaps, times)
        return result


def main():
    src = version()
    chosen = policy.selected()
    with ProcessPoolExecutor(max_workers=3) as pool:
        runs = dict(zip(cache.REG, pool.map(worker, cache.REG), strict=True))
    labels = assessment.labels('regression')
    summaries = {}
    for mode in MODES:
        expected = policy.read('regression')['modes'][mode]
        rows = [(label, *runs[i][mode][:2]) for i, label in labels.items()]
        report = assessment.table(rows)
        info = {}
        for name in NAMES:
            g = [a[mode][2][name] for a in runs.values()]
            info[name] = dict(max_m=max(r[0] for r in g), over_mm=sum(r[1] for r in g),
                              scores=report['scores'][name], screens=report['screens'][name])
            if (any(expected[k][name] != report[k][name] for k in ('screens', 'scores'))
                    or info[name]['over_mm'] or info[name]['max_m'] > .001):
                print(mode, name, info[name], flush=True)
                raise ValueError('Live and batch disagree')
        summaries[mode] = info
    times = np.concatenate([a[m][3] for m in MODES for a in runs.values()])
    timing = dict(median_ms=float(np.median(times)), p95_ms=float(np.percentile(times, 95)),
                  max_ms=float(times.max()))
    sv.train.dump(fit.LOCAL/'latency.json', timing)
    print(timing)
    if src != version():
        raise ValueError('Source changed')
    sv.train.dump(HERE/'online.json', dict(source=src, method=chosen, modes=summaries))


if __name__ == '__main__':
    main()
