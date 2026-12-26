"""Freeze before calling the validation input reader and score after forecasting."""
from collections import Counter
import numpy as np
from heading_drift.train import geo
from . import arrival
from .model import (HERE, stamp, save, read, require, capture, source, VAL)
from .inputs import screens, view
from .run import score


def forecast(model, cut):
    records = {}
    stats = dict(diagnostic=Counter(), selected=Counter())
    cache = screens()
    for site, count in VAL.items():
        spec = geo(site)[0]
        for i in range(count):
            t, origin, a = view(cache, site, i, 'research')
            u, other, b = view(cache, site, i, 'none')
            np.testing.assert_array_equal(t, u)
            np.testing.assert_array_equal(origin, other)
            job = site, 'validation', i
            with np.load(source(job), allow_pickle=False) as f:
                start = f['POSI'][0]
            clock = np.r_[start[0], t]
            data = capture(*job)
            row = arrival.observations(clock, data, spec, start[3])
            results = {}
            if row is not None:
                n = len(t) // 2
                half = arrival.observations(clock[:n+1], {k: z[z[:, 0] <= t[n-1]]
                     for k, z in data.items()}, spec, start[3])
                np.testing.assert_array_equal(half['base'], row['base'][:n])
                np.testing.assert_array_equal(half['ix'], row['ix'][row['ix'] < n])
                p = arrival.prob(model, row)
                reduced = arrival.prob(model, half)
                np.testing.assert_allclose(reduced, p[:len(reduced)], atol=1.e-9, rtol=0.)
                results['prior'] = row['base']
                for key, limit in [('diagnostic', .5), ('selected', cut)]:
                    active, requests = arrival.early(row, p, limit)
                    first, _ = arrival.early(half, reduced, limit)
                    np.testing.assert_array_equal(first, active[:n])
                    results[key] = active
                    stats[key].update(arrival.followup(row['base'], active, requests))
            records[site, i] = (t, origin, dict(research=a, none=b), results)
    return records, stats


def evaluate(data):
    prior = read(HERE / 'support.json')['ipin']
    out = {}
    for (site, i), (t, origin, screens_by_mode, forecasts) in data.items():
        with np.load(source((site, 'validation', i)), allow_pickle=False) as z:
            truth = z['POSI']
        for k, screen in screens_by_mode.items():
            counts = out.setdefault(k, {})
            for key in ('prior', 'diagnostic', 'selected'):
                current = screen.copy()
                if forecasts:
                    current[:, 2] = forecasts[key]
                sample, hit = score(t, current, truth, origin)
                if key == 'prior':
                    control = hit
                sample.update(gained=int(sum(hit & ~control)), lost=int(sum(control & ~hit)))
                counts.setdefault(key, Counter()).update(sample)
    gate = True
    for k, group in out.items():
        for name, count in group['prior'].items():
            require(count == prior[k]['prior'][name], 'Baseline drift')
        a, b = group['prior'], group['selected']
        if not (b['pass5'] > a['pass5'] and b['returns'] <= a['returns'] and
                all(b[n] >= a[n] for n in ('pass3', 'floor', 'change5'))):
            gate = False
    return out, gate


def run():
    for name in ('freeze.json', 'support-lock.json'):
        data = read(HERE / name)
        for p, signature in data.get('inputs', data).items():
            require(signature == stamp(HERE / p), 'Inputs changed')
    files = {p: stamp(HERE / p) for p in ('arrival.py', 'arrival_eval.py', 'ARRIVAL.md', 'expiry.json',
                                                        'support.json', 'freeze.json', 'support-lock.json')}
    model, meta = arrival.train()
    save('arrival-lock.json', dict(fit=meta, inputs=files))
    print('Frozen', meta['full']['frames'], meta['full']['positives'], meta['chosen'], flush=True)
    records, stats = forecast(model, meta['chosen'])
    result, gate = evaluate(records)
    print(stats, gate)
    for mode, values in result.items():
        print(mode, [(k, v['pass5'], v['pass3'], v['floor'], v['returns']) for k, v in values.items()])
    save('arrival.json', dict(freeze=stamp(HERE / 'arrival-lock.json'), development=True, postHoc=True,
             fieldVerified=False, accepted=gate, followup=stats, ipin=result))


if __name__ == '__main__':
    run()
