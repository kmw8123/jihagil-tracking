"""Observe early floor reversions and replay one measurement-conditioned extension."""
import numpy as np
from collections import Counter
from recovery.guard import guarded
from heading_drift.train import geo
from .model import HERE, read, stamp, save, require, train, sensor, capture, source, delayed
from .support import LAG
from .recheck import positions, observed_positions


def extend(base, earlier, z, level, height):
    book = {k: h for k, h in zip(level, height, strict=True)}
    result = np.full_like(earlier, np.nan)
    launch, goal, until = None, None, None
    for i, current in enumerate(base):
        valid = np.isfinite(current) and np.isfinite(earlier[i]) and np.isfinite(z[i])
        if not valid or (launch is not None and base[launch] != current):
            launch = None
        if not valid:
            continue
        result[i] = earlier[i]
        if earlier[i] != current:
            if launch is None:
                launch, goal, until = i, earlier[i], i + 2 * LAG
            continue
        if launch is None:
            continue
        if i >= until or i - launch < LAG:
            launch = None
            continue
        dist = abs(z[i] - book[goal])
        start = abs(z[launch] - book[goal])
        near = dist < abs(z[i] - book[current])
        past = np.abs(z[launch:i + 1] - book[goal])
        closer = np.all(np.diff(past) < 0.)
        if dist < start and (near or closer) and (i == launch + LAG or dist < past[-2]):
            result[i] = goal
        else:
            launch = None
    return result


def events(base, layer):
    # Score after inference only. Classify a delayed catch-up, not physical truth.
    change = np.isfinite(base) & np.isfinite(layer) & (base != layer)
    r = Counter()
    for i in np.flatnonzero(change & ~np.r_[False, change[:-1]]):
        j = i + 1
        while j < len(base) and change[j] and layer[j] == layer[i] and base[j] == base[i]:
            j += 1
        r['starts'] += 1
        if j == len(base):
            r['censored'] += 1
        elif base[j] == layer[i]:
            r['confirmed'] += 1
        elif layer[j] == base[j] == base[i]:
            r['reverted'] += 1
            if j - i == LAG:
                r['atExpiry'] += 1
            if np.any(base[j + 1:j + 1 + LAG] == layer[i]):
                r['thenConfirmed'] += 1
        else:
            r['other'] += 1
    return r


def run():
    frozen = read(HERE / 'freeze.json')
    for p, h in list(frozen['inputs'].items()) + list(read(HERE / 'support-lock.json').items()):
        require(stamp(HERE / p) == h, 'Source changed')
    models, fit = train()
    require(fit == frozen['fit'], 'Model changed')
    files = {p: stamp(HERE / p) for p in ('support.json', 'support-lock.json', 'EXPIRY.md', 'expiry.py')}
    save('expiry-lock.json', files)
    print('Observer locked', flush=True)
    inputs = positions(models)
    history = {'preview': Counter(), 'extended': Counter()}
    for (site, i), (t, _, _, floors) in inputs.items():
        if not floors:
            continue
        spec = geo(site)[0]
        level = spec['levels']
        height = spec.get('heights', level * spec['height'])
        data = capture(site, 'validation', i)
        with np.load(source((site, 'validation', i)), allow_pickle=False) as f:
            launch = f['POSI'][0]
        require(abs(t[0] - .5 - launch[0]) < 1.e-6, 'Time')
        p, _ = sensor(data, np.r_[launch[0], t])
        delayed_floor = guarded(dict(p=delayed(p, LAG)), spec, launch[3])
        b, e = floors['prior'], floors['preview']
        np.testing.assert_array_equal(b, delayed_floor[:, 1])
        v = delayed_floor[:, 0]
        u = extend(b, e, v, level, height)
        n = len(t) // 2
        np.testing.assert_array_equal(u[:n], extend(b[:n], e[:n], v[:n], level, height))
        for k, layer in [('preview', e), ('extended', u)]:
            history[k].update(events(b, layer))
        floors['extended'] = u
    reference = read(HERE / 'results.json')['ipin']
    q = observed_positions(inputs, reference)
    require(q == read(HERE / 'support.json')['ipin'], 'Guarded replay changed')
    # Existing scorer consumes the extra arm under its original slot.
    for _, _, _, d in inputs.values():
        if d:
            d['preview'] = d['extended']
    after = observed_positions(inputs, reference)
    improved = True
    for k, stats in q.items():
        new = stats['extended'] = after[k]['preview']
        prior = stats['prior']
        if not (new['pass5'] > prior['pass5'] and new['returns'] <= prior['returns'] and
                all(new[a] >= prior[a] for a in ('floor', 'pass3', 'change5'))):
            improved = False
        print(k, new)
    print(history)
    save('expiry.json', dict(source=stamp(HERE / 'expiry-lock.json'), fieldVerified=False,
         postHoc=True, timingPass=improved, events=history, ipin=q))


if __name__ == '__main__':
    run()
