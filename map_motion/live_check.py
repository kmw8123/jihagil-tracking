"""Independent streaming replay from event dictionary to a single selected display."""
from time import perf_counter_ns
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
from field16 import assessment
from uah_trial import tracker
from . import compute, policy, motion, surface, filter as model, stream, stamps, HERE
from .inputs import sv, cache, load

MODES = ('full','none')


def run(i):
    cv2.setNumThreads(1)
    choice = policy.selected()
    kind, view = choice['kind'], choice['view']
    a = load(i)
    _, _, events = cache.load(i)
    data = {}
    for mode in MODES:
        sim = model.Plane(surface.surface(a), a['launch'].item(), motion.coefficients(i), kind)
        show = model.Display()
        base = a[mode]
        actual = np.empty_like(base)
        times = []
        carry = 0j
        seen = None
        fixes = 0
        for j, f in enumerate(a['floor']):
            begin = perf_counter_ns()
            v = a['velocity'][j]
            carry = .45*carry+.55*v
            z = np.zeros(12,complex)
            weight = np.zeros(12)
            if mode == 'full' and j in events:
                seen = j
                raw = tracker.evidence(events[j],f,carry)
                if raw is not None:
                    loc, p, confidence = raw
                    z[:len(p)] = loc
                    weight[:len(p)] = confidence*p
                    fixes += 1
            age = np.inf if seen is None else a['t'][j]-a['t'][seen]
            pos, strength, step = sim.tick(f, a['heading'][j], v, a['turn'][j], a['rise'][j],
                                           a['gps'][j], a['mag'][j], a['power'][j], z, weight, base[j])
            target = stream.adjusted(complex(*base[j,:2]), pos[0], strength[0], age)[view]
            actual[j] = show.tick(target, step, f)
            times.append((perf_counter_ns()-begin)/1.e6)
            if age != a[mode+'_age'][j]:
                raise ValueError('Radio clock drift')
        expected = compute.results('regression', kind, i, mode)[0][view]
        np.testing.assert_array_equal(expected[:,2], actual[:,2])
        err = np.linalg.norm(actual[:,:2]-expected[:,:2],axis=1)
        if err.max() > .001 or (mode == 'none' and fixes):
            raise ValueError('Different online estimator')
        data[mode] = dict(display=actual, age=a[mode+'_age'], times=times,
                          max_m=float(err.max()), over_mm=int((err>.001).sum()), fixes=fixes)
        print(mode,len(actual),err.max(),fixes,flush=True)
    return data


def main():
    choice = policy.selected()
    kind, view = choice['kind'], choice['view']
    src = stamps('live_check.py regression.json choice.json ../uah_trial/tracker.py')
    with ProcessPoolExecutor(max_workers=3) as pool:
        output = dict(zip(cache.REG,pool.map(run,cache.REG),strict=True))
    labels = assessment.labels('regression')
    summary = {}
    for mode in MODES:
        ref = policy.read('regression')['tables'][kind]['modes'][mode]
        rows = [(label, {'prior':output[i][mode]['display']},output[i][mode]['age'])
                for i,label in labels.items()]
        report = assessment.table(rows)
        result = {k:report[k]['prior'] for k in ('screens','scores')}
        if any(v != ref[k][view] for k,v in result.items()):
            raise ValueError('Online scores changed')
        items = [o[mode] for o in output.values()]
        result.update(max_m=max(x['max_m'] for x in items),over_mm=sum(x['over_mm'] for x in items),
                      fixes=sum(x['fixes'] for x in items))
        summary[mode] = result
    t = np.concatenate([o[m]['times'] for o in output.values() for m in MODES])
    print('Timing',len(t),np.percentile(t,[50,95,100]))
    times = dict(ticks=len(t),median_ms=round(float(np.median(t)),4),
                 p95_ms=round(float(np.percentile(t,95)),4), max_ms=round(float(t.max()),4))
    sv.train.dump(HERE/'online.json',dict(source=src,kind=kind,view=view,modes=summary,timing=times))


if __name__ == '__main__':
    main()
