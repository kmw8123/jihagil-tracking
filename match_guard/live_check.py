"""Tick-by-tick comparison with the matching and display code used in evaluation."""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter_ns
import numpy as np
from threadpoolctl import threadpool_limits
from field16 import prepare, model, assessment
from field16.prepare import cache
from . import (live, train, predict, longer, select, evaluate, HERE, LOCAL, stamps, sv)

POLICIES = ('relative', 'double', 'double_guard', 'transfer', 'cross', 'cross_guard')


def version():
    return stamps('live.py live_check.py development.json regression.json choice.json')


def issue(job):
    i, bank, long = job
    with threadpool_limits(limits=1):
        s = live.Stream(bank, long, train.load())
        a = prepare.load(i)
        args = predict.inputs(a)[:-1]+(a['velocity'], a['full'], a['full_age'])
        views = {k: np.empty_like(a['full']) for k in POLICIES}
        latency = np.empty(len(a['t']))
        for j, obs in enumerate(zip(*args, strict=True)):
            t = perf_counter_ns()
            rows = s.tick(*obs)
            latency[j] = (perf_counter_ns()-t)/1.e6
            for k, row in rows.items():
                views[k][j] = row
        batch = evaluate.produce(i)[0]['full'][0]
        stats = {}
        for k in POLICIES:
            np.testing.assert_array_equal(views[k][:, 2], batch[k][:, 2])
            e = np.linalg.norm(views[k][:, :2]-batch[k][:, :2], axis=1)
            stats[k] = float(e.max()), int((e > .001).sum())
        print(i, len(latency), stats, flush=True)
        views['prior'] = a['full']
        return views, stats, latency


def main():
    src = version()
    selected = select.checked()
    origin = prepare.load(cache.REG[0])['origin']
    _, bank = model.build(None, origin)
    long = longer.build(None, origin)
    with ProcessPoolExecutor(max_workers=3) as pool:
        tests = [(i, bank, long) for i in cache.REG]
        runs = dict(zip(cache.REG, pool.map(issue, tests), strict=True))
    rows = [(lab, runs[i][0], prepare.load(i)['full_age'])
            for i, lab in assessment.labels('regression').items()]
    checks = assessment.checked('regression', 'full', rows)
    baseline = sv.train.jsonfile(HERE/'regression.json')['modes']['full']
    details = {}
    for k in POLICIES:
        scores = checks['scores'][k] == baseline['scores'][k]
        screens = checks['screens'][k] == baseline['screens'][k]
        details[k] = dict(score_match=scores, screen_match=screens,
                          over_mm=sum(r[1][k][1] for r in runs.values()),
                          max_m=max(r[1][k][0] for r in runs.values()))
        if not scores or not screens or details[k]['over_mm']:
            raise ValueError('Stream mismatch: '+k)
    timings = np.concatenate([u[2] for u in runs.values()])
    perf = dict(median_ms=float(np.median(timings)), p95_ms=float(np.percentile(timings, 95)),
                max_ms=float(timings.max()))
    sv.train.dump(LOCAL/'latency.json', perf)
    print(perf)
    if src != version():
        raise ValueError('Streaming configuration changed')
    sv.train.dump(HERE/'online.json', dict(source=src, selected=selected,
                  ticks=len(timings), policies=details, report=checks))


if __name__ == '__main__':
    main()
