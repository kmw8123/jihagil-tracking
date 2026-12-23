"""Dual-radio slot model, without the Wi-Fi-only slot substitution at BLE sites."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from threadpoolctl import threadpool_limits
from signal_path.prepare import local
from slot_signal.realtime import site
from slot_signal.export import verify_asset
from . import CASES, SITES, HERE, digest, check, read, version
from . import replay as core

r = core.r


def signature():
    extra = 'REGISTERED.md registered.py ../slot_signal/export.py ../slot_signal/training.json ' \
            '../slot_signal/realtime.py ../slot_signal/orbit_eval.py ../slot_signal/features.py'
    return version() | {f: digest(HERE / f) for f in extra.split()}


def predict(job, d, center, acc, aux, raw, model, keys, mode):
    seen, packets = core.mask(aux, raw, d['start'][0], mode)
    inputs = r.build(d['t'], acc, seen)
    both, valid = inputs['combined']
    x = r.causal(both, d['v'], 'combined')
    pts, p = r.likelihood(model['base'], (x, valid))
    np.testing.assert_array_equal(pts, d['pts'])
    slots, ready = r.context(r.events(packets, d['t'], keys))
    if mode == 'none':
        check(not ready.any() and not slots.any(), 'Leaked observation')
    if ready.any():
        b = r.likelihood(model['radio'], (r.mix(x, slots, 'full'), ready))[1]
        p = r.combine(p, b, ready, .5)
    q = core.fixed(d, center, p)
    return p, core.display(job, q), int(ready.sum())


def one(job):
    year, part, i = job
    check(year in SITES and part == 'validation' and job in r.jobs(), 'Development only')
    with threadpool_limits(limits=1):
        old = r.load(local(job))
        d = {k:old[k] for k in ('v','delta','t','start','origin','ref','pressure','pts')}
        center = r.load(r.dest(job))['plain']
        with np.load(r.source(job),allow_pickle=False) as f:
            acc = f['ACCE']
        aux, raw = r.load(r.target(job)), r.load(r.file(job))
        weights, keys = site(year)
        # Some legacy loaders mutate a cached dictionary at Wi-Fi-only sites.
        # Explicitly select the released dual-channel classifier in every worker.
        model = dict(base=weights['base'],radio=(verify_asset(year,'full'),weights['base'][1]))
        has_ble = bool(len(aux['BLE4']))
        paths, clocks = {}, Counter()
        for mode in CASES:
            other = {'ble':'none', 'full':'wifi'}.get(mode)
            if not has_ble and other:
                paths[mode], clocks[mode] = paths[other], clocks[other]
            else:
                p, view, n = predict(job, d, center, acc, aux, raw, model, keys, mode)
                paths[mode], clocks[mode] = view, n
                if not i:
                    cut = len(d['t'])//2
                    end = d['t'][cut-1]
                    short = d | {k:d[k][:cut] for k in ('v','delta','t')}
                    short_aux = {k:a[a[:,0]<=end] for k,a in aux.items()}
                    short_reg = {k:a[raw['time']<=end] for k,a in raw.items()}
                    a,b,_ = predict(job, short, center[:cut], acc[acc[:,0]<=end], short_aux,
                                    short_reg, model, keys, mode)
                    np.testing.assert_allclose(a, p[:cut], rtol=0., atol=1.e-6)
                    np.testing.assert_allclose(b, view[:cut], rtol=0., atol=1.e-6)
                    clocks['prefixes'] += 1
            if mode == 'wifi' and not has_ble or mode == 'full' and has_ble:
                np.testing.assert_allclose(p, old['p'], atol=1.e-6, rtol=0.)
        return (year,i,d['t'],d['origin'],bool(d['pressure']),paths), has_ble, clocks


def main():
    src = signature()
    jobs = list(r.jobs())
    check(len(jobs) == len(set(jobs)) == 63, 'Unmatched jobs')
    data = []
    clocks = defaultdict(Counter)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for j,(item,ble,count) in enumerate(pool.map(one,jobs),1):
            clocks[item[0]].update(count)
            clocks['all'].update(count)
            data.append((item,ble))
            if j % 10 == 0:
                print('registered forecasts', j, flush=True)
    check(signature()==src, 'Model changed')
    rows = defaultdict(list)
    for record,ble in data:
        sample = core.ev.row(*record)
        for key in ('all',sample['site'],'ble_present' if ble else 'ble_absent'):
            rows[key].append(sample)
    groups = {}
    for key, values in rows.items():
        labeled = [val | dict(values={'masked' if k=='none' else k:v for k,v in val['values'].items()})
                   for val in values]
        group = core.ev.group(labeled)
        group['scores']['none'] = group['scores'].pop('masked')
        # Also compare adding BLE when Wi-Fi is already on.
        group['paired']['wifi_to_full'] = core.ev.group([
            val | dict(values={'masked':val['values']['wifi'], 'full':val['values']['full']})
            for val in values])['paired']['full']
        groups[key] = group
    report = dict(source=src,registered_ticks=clocks,groups=groups)
    for mode, row in groups['all']['scores'].items():
        print(mode,row['pass3'],row['pass5'],row['floor_count'])
    out = json.dumps(report,allow_nan=False,indent=2) + '\n'
    target = HERE/'registered.json'
    check(len(out.encode()) < 180000, 'Large report')
    if target.exists():
        check(read('registered')==report,'Changed registered scores')
    else:
        with target.open('x',encoding='utf8',newline='\n') as f:
            f.write(out)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
