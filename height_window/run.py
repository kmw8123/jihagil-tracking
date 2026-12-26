"""IPIN training-only lag calibration, then two previously used development cohorts."""
from collections import Counter
import numpy as np
import sklearn
from tracking.evaluate import evaluate
from perfloc_track import marks
from .model import HERE, read, save, stamp, train, require, ARMS, LAGS, source
from .inputs import ipin, nist

FILES = """PLAN.md model.py run.py inputs.py ../temporal_vote/freeze.json ../temporal_vote/scores.json
../perfloc_track/turns.py ../perfloc_track/marks.py ../perfloc_track/raw.py ../perfloc_track/scores.json
../perfloc_source/height.py ../tracking/motion.py ../tracking/filter.py ../tracking/evaluate.py
../signal_match/train.py ../heading_drift/train.py ../multifloor_heading/track.py ../floor_integral/transfer.py""".split()


def vertical(data):
    out = {}
    prior = read(HERE / '../perfloc_track/scores.json')
    require(len(data) == 24, 'NIST development coverage')
    for lag in LAGS:
        results = {}
        for (task, device), (start, t, tracks) in data.items():
            group = {'AS4': 'stairs', 'AS5': 'lift'}.get(task, 'other')
            labels = marks.labels(task, device)
            require(labels[0, 0] == start, 'NIST start')
            times = (np.rint(labels[1:, 0] * 1000) - round(start * 1000)) * .001
            target = labels[1:, 3] - labels[0, 3]
            err = {}
            for arm in ARMS:
                e = np.full(len(times), np.nan)
                if len(t):
                    j = np.searchsorted(t, times, side='right') - 1
                    ok = (j >= 0) & (times - t[j] <= .501)
                    e[ok] = tracks[lag][arm][j[ok]] - target[ok]
                err[arm] = e
            base = abs(err['prior']) <= 1
            if lag == 0:
                expected = prior['tasks'][task][device]['scores']['both']['within_1m']
                require(int(base.sum()) == expected, 'Historical NIST control')
            for arm, e in err.items():
                hit = abs(e) <= 1
                for subset in (group, 'all'):
                    r = results.setdefault(subset, {}).setdefault(arm, Counter())
                    r.update(points=len(e), missing=int(np.isnan(e).sum()),
                             hit1=int(hit.sum()), hitHalf=int(sum(abs(e) <= .5)),
                             gained=int(sum(~base & hit)), lost=int(sum(base & ~hit)),
                             absoluteMm=round(float(np.nansum(abs(e)) * 1000)))
        out[str(lag)] = results
    return out


def flips(z):
    j = np.flatnonzero(np.isfinite(z[1:]) & np.isfinite(z[:-1]) & (z[1:] != z[:-1])) + 1
    return len(j), sum(int(z[k - 1] == z[m] and m - k <= 20 and np.isfinite(z[k:m]).all())
                       for k, m in zip(j[:-1], j[1:]))


def score(t, pos, labels, center):
    e = evaluate(t, pos, labels, center)
    d, same, change = e[:, 0], e[:, 1] == 1, e[:, 2] == 1
    good, near = np.isfinite(d), d <= 5
    hit = same & near
    bad = ~hit
    switches, returns = flips(pos[:, 2])
    r = dict(walks=1, points=len(d), ticks=len(t), pass3=int(sum(same & (d <= 3))),
             pass5=int(hit.sum()), floor=int(same.sum()), missing=int(sum(~good)),
             wrongXY=int(sum(same & ~near)), wrongFloor=int(sum(good & ~same)),
             both=int(sum(good & ~same & ~near)), change=int(sum(change)),
             change5=int(sum(change & hit)), switches=switches, returns=returns,
             exitRuns=int(sum(bad & np.r_[True, hit[:-1]])), recoveries=int(sum(bad[:-1] & hit[1:])),
             last=int(hit[-1]))
    require(r['pass5'] + r['missing'] + r['wrongXY'] + r['wrongFloor'] == r['points'], 'Failures')
    return r, hit


def joint(data):
    old = read(HERE / '../temporal_vote/scores.json')['scores']
    out = {}
    require(len(data) == 63, 'Validation coverage')
    for channel in ('research', 'none'):
        channel_rows = out[channel] = {}
        for lag in LAGS:
            results = channel_rows[str(lag)] = {}
            for (site, i), (t, center, originals, modes) in data.items():
                with np.load(source((site, 'validation', i)), allow_pickle=False) as f:
                    labels = f['POSI']
                baseline = originals[channel]
                reference = None
                for arm in ('screen', *ARMS):
                    pos = baseline.copy()
                    if modes and arm != 'screen':
                        pos[:, 2] = modes[lag][arm]
                    r, hit = score(t, pos, labels, center)
                    if arm == 'screen':
                        reference = hit
                    if arm == 'prior':
                        baro = hit
                    r['gained'] = int(sum(hit & ~reference))
                    r['lost'] = int(sum(~hit & reference))
                    if arm != 'screen':
                        r['gainedFromPressure'] = int(sum(hit & ~baro))
                        r['lostFromPressure'] = int(sum(~hit & baro))
                    for subset in ('all', 'pressure' if modes else 'missingPressure'):
                        results.setdefault(subset, {}).setdefault(arm, Counter()).update(r)
            for key in ('points', 'walks', 'floor', 'pass3', 'pass5', 'change', 'change5'):
                require(results['all']['screen'][key] == old[channel]['groups']['all']['cautious'][key],
                        'Historical position control ' + key)
    return out


def passes(z, xy):
    for lag, result in z.items():
        for group in ('stairs', 'lift', 'other'):
            a, b = (result[group][arm]['hit1'] for arm in ('prior', 'combined'))
            if b < a or (group == 'stairs' and b == a):
                return False
        for channel in xy.values():
            r = channel[lag]['all']
            for method in ('prior', 'screen'):
                if any(r['combined'][k] < r[method][k] for k in ('floor', 'pass3', 'pass5', 'change5')):
                    return False
                if r['combined']['returns'] > r[method]['returns']:
                    return False
    return True


def main():
    inputs = {f: stamp(HERE / f) for f in FILES}
    models, fit = train()
    save('freeze.json', dict(inputs=inputs, fit=fit, sklearn=sklearn.__version__))
    print('Training locked', fit['counts'], flush=True)
    aux = nist(models)
    print('NIST streams ready', len(aux), flush=True)
    primary = ipin(models)
    print('IPIN streams ready', len(primary), flush=True)
    z, xy = vertical(aux), joint(primary)
    require(inputs == {f: stamp(HERE / f) for f in FILES}, 'Sources changed')
    result = dict(freeze=stamp(HERE / 'freeze.json'), reusedDevelopment=True, testOpened=False,
                  fieldVerified=False, accepted=passes(z, xy), nist=z, ipin=xy)
    save('results.json', result)
    for lag in z:
        for g in ('stairs', 'lift', 'other', 'all'):
            print(lag, g, [r['hit1'] for r in z[lag][g].values()])
        for k in xy:
            print(lag, k, [(r['floor'], r['pass5'], r['returns']) for r in xy[k][lag]['all'].values()])


if __name__ == '__main__':
    main()
