"""Same frozen regressors, same development input. No pressure wait on the bias estimate."""
from collections import Counter
import numpy as np
from perfloc_track import raw, marks, turns
from recovery.guard import guarded
from heading_drift.train import geo
from .model import (read, stamp, HERE, VAL, source, sensor, capture, require, delayed,
                    save, train, SCALE)
from .inputs import screens, view
from .run import score
from .support import LAG, confirm, supported

NAMES = ('prior', 'combined', 'stable')


def p_now(p, x, models):
    a, b = supported(p, x, models)
    cut = len(p) // 2
    c, d = supported(p[:cut], x[:cut], models)
    for full, short in [(a, c), (b, d)]:
        np.testing.assert_array_equal(full[:cut], short)
    return dict(prior=np.zeros_like(a), combined=a, stable=b)


def devices(models):
    raw.ready()
    frames = {}
    for task in raw.TASKS:
        for device in raw.DEVICES:
            start = marks.start(task, device)[0]
            data = raw.load(task, device)
            t, prev, _ = turns.predict(data, start)
            tracks = {}
            if len(t):
                waves = {}
                for k in ('PRES', 'ACCE', 'GYRO'):
                    v = data[k].copy()
                    v[:, 0] = (np.rint(v[:, 0] * 1000.) - round(start * 1000.)) * .001
                    waves[k] = v
                p, imu = sensor(waves, t)
                predicted = p_now(p, imu, models)
                tracks = {k: delayed(prev['both'], LAG) + y for k, y in predicted.items()}
            frames[task, device] = (t, tracks)
    return frames


def observed_heights(frames, control):
    totals = {}
    for (task, device), (t, tracks) in frames.items():
        y = marks.labels(task, device)
        u = (np.rint(y[1:, 0] * 1000) - round(y[0, 0] * 1000)) * .001
        category = {'AS4': 'stairs', 'AS5': 'lift'}.get(task, 'other')
        for name in NAMES:
            err = np.full(len(u), np.nan)
            if len(t):
                i = np.searchsorted(t, u, side='right') - 1
                ok = (i >= 0) & (u - t[i] <= .501)
                err[ok] = tracks[name][i[ok]] - (y[1:, 3] - y[0, 3])[ok]
            hit = abs(err) <= 1.
            if name == 'prior':
                ref = hit
            for g in [category, 'all']:
                row = totals.setdefault(g, {}).setdefault(name, Counter())
                row.update(points=len(u), missing=int(np.isnan(err).sum()), hit1=int(hit.sum()),
                           hitHalf=int(sum(abs(err) <= .5)), gained=int(sum(hit & ~ref)),
                           lost=int(sum(~hit & ref)), absoluteMm=round(float(np.nansum(abs(err)) * 1000)))
    for g in totals:
        for name in NAMES[:2]:
            require(totals[g][name] == control[g][name], 'Earlier height replay drift')
    return totals


def positions(models):
    files = screens()
    forecasts = {}
    for site, count in VAL.items():
        spec = geo(site)[0]
        for i in range(count):
            t, origin, a = view(files, site, i, 'research')
            s, other, b = view(files, site, i, 'none')
            np.testing.assert_array_equal(t, s)
            np.testing.assert_array_equal(origin, other)
            job = (site, 'validation', i)
            with np.load(source(job), allow_pickle=False) as f:
                start = f['POSI'][0]
            p, imu = sensor(capture(*job), np.r_[start[0], t])
            z = {}
            if np.isfinite(p[0]):
                corrections = p_now(p, imu, models)
                def floors(v):
                    layer = guarded(dict(p=v), spec, start[3])[:, 1]
                    layer[~np.isfinite(v[1:])] = np.nan
                    return layer
                z['normalGuard'] = floors(p)
                past = delayed(p, LAG)
                for key in NAMES:
                    z[key] = floors(past * np.exp(-corrections[key] / SCALE))
                z['preview'] = confirm(z['prior'], z['stable'], corrections['stable'][1:], spec['levels'])
                n = len(t) // 2
                np.testing.assert_array_equal(z['preview'][:n], confirm(
                    z['prior'][:n], z['stable'][:n], corrections['stable'][1:n+1], spec['levels']))
            forecasts[site, i] = (t, origin, dict(research=a, none=b), z)
    return forecasts


def observed_positions(frames, control):
    out = {}
    for (site, i), (t, center, screen, floors) in frames.items():
        with np.load(source((site, 'validation', i)), allow_pickle=False) as f:
            labels = f['POSI']
        for k, base in screen.items():
            stats = out.setdefault(k, {})
            for arm in ('prior', 'combined', 'stable', 'preview', 'normalGuard', 'screen'):
                pos = base.copy()
                if floors and arm != 'screen':
                    pos[:, 2] = floors[arm]
                counts, hits = score(t, pos, labels, center)
                if arm == 'prior':
                    ref, old = hits, pos[:, 2].copy()
                counts.update(gained=int(sum(hits & ~ref)), lost=int(sum(~hits & ref)),
                              edits=int(sum(pos[:, 2] != old)))
                stats.setdefault(arm, Counter()).update(counts)
    for k, row in out.items():
        for key in ('points', 'floor', 'pass3', 'pass5', 'returns'):
            require(row['screen'][key] == control[k]['4']['all']['screen'][key], 'Control mismatch')
    return out


def verdict(n, x):
    gains = [n[g]['stable']['hit1'] - n[g]['prior']['hit1'] for g in ('stairs', 'lift', 'other')]
    if min(gains) < 0 or max(gains[:2]) <= 0:
        return False
    for rows in x.values():
        a, b = rows['prior'], rows['preview']
        if b['returns'] > a['returns'] or any(b[k] < a[k] for k in ('pass3', 'pass5', 'floor', 'change5')):
            return False
    return True


def run():
    lock = read(HERE / 'freeze.json')
    for path, h in lock['inputs'].items():
        require(stamp(HERE / path) == h, 'Prior changed')
    q = read(HERE / 'results.json')
    files = {p: stamp(HERE / p) for p in ('SUPPORT.md', 'support.py', 'recheck.py',
                                          '../recovery/guard.py', 'freeze.json', 'results.json')}
    models, trained = train()
    require(trained == lock['fit'], 'Different fitted model')
    save('support-lock.json', files)
    print('Models reproduced, observer locked', flush=True)
    phones, views = devices(models), positions(models)
    nist = observed_heights(phones, q['nist']['4'])
    ipin = observed_positions(views, q['ipin'])
    check = verdict(nist, ipin)
    save('support.json', dict(freeze=stamp(HERE / 'support-lock.json'), postHoc=True,
                              fieldVerified=False, accepted=check, nist=nist, ipin=ipin))
    print('passes', check)
    for k, v in nist.items():
        print(k, [d['hit1'] for d in v.values()])
    for k, v in ipin.items():
        print(k, [(arm, r['floor'], r['pass3'], r['pass5'], r['change5'], r['returns']) for arm, r in v.items()])


if __name__ == '__main__':
    run()
