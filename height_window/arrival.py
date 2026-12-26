"""One candidate arrival is permitted per change of the delayed pressure baseline."""
from collections import Counter
import hashlib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from heading_drift.train import geo
from recovery.guard import guarded
from .model import sensor, capture, source, VAL, N, design, delayed, require
from .run import flips
from .support import LAG

CUTS = (.50, .60, .70, .80, .90, .95, .99)


def observations(clock, data, spec, initial):
    p, imu = sensor(data, clock)
    if not np.isfinite(p[0]):
        require(not np.isfinite(p).any(), 'Late barometer')
        return None
    past = delayed(p, LAG)
    h, base = guarded(dict(p=past), spec, initial).T
    base[~np.isfinite(past[1:])] = np.nan
    x, valid = design(p, imu, LAG)
    level = spec['levels']
    height = spec.get('heights', level * spec['height'])
    require(np.all(np.diff(height) > 0.), 'Unordered elevations')
    src = np.searchsorted(level, base).clip(0, len(level)-1)
    trend = np.sign(x[1:, 2])
    dest = src + trend.astype(int)
    offset = h - height[src]
    ok = (valid[1:] & np.isfinite(base) & (offset * trend > 0.)
          & (dest >= 0) & (dest < len(level)))
    j = np.flatnonzero(ok)
    span = abs(height[dest[j]] - height[src[j]])
    # The .34 m difference threshold is the current guarded() crossing rule.
    dist = (span + .34) / 2. - abs(offset[j])
    features = np.column_stack([x[1:][j], span, abs(offset[j])/span, dist, trend[j]])
    require(np.isfinite(features).all() and features.shape == (len(j), 24), 'Input features')
    return dict(base=base, ix=j, target=level[dest[j]], features=features)


def training():
    groups = {}
    for site, count in N.items():
        tests = groups[site] = []
        spec = geo(site)[0]
        for i in range(count):
            job = site, 'train', i
            with np.load(source(job), allow_pickle=False) as f:
                start = f['POSI'][0]
            raw = capture(*job)
            if not len(raw['PRES']):
                continue
            seconds = raw['PRES'][-1, 0] - start[0]
            t = start[0] + np.arange(int(2 * seconds) + 1) * .5
            r = observations(t, raw, spec, start[3])
            if r is not None:
                tests.append(r)
    return groups


def fit(groups, hold=None):
    features, labels = [], []
    for site, items in groups.items():
        if site == hold:
            continue
        for r in items:
            n = len(r['base'])
            j = r['ix']
            within = j + LAG < n
            # Only training labels can see the four subsequent observations.
            y = np.zeros(len(j), dtype=bool)
            for k in range(1, LAG+1):
                y[within] |= r['base'][j[within]+k] == r['target'][within]
            features.append(r['features'][within])
            labels.append(y[within])
    x, y = np.vstack(features), np.concatenate(labels)
    model = ExtraTreesClassifier(n_estimators=96, max_depth=12, min_samples_leaf=8,
            max_features=.7, random_state=20261226, n_jobs=1).fit(x, y)
    require(model.classes_.tolist() == [False, True], 'Class order')
    dig = hashlib.sha256()
    for tree in model.estimators_:
        for k in ('feature', 'threshold', 'children_left', 'children_right', 'value'):
            dig.update(getattr(tree.tree_, k).tobytes())
    return model, dict(frames=len(y), positives=int(y.sum()), trees=dig.hexdigest())


def prob(model, r):
    return model.predict_proba(r['features'])[:, 1] if len(r['ix']) else np.empty(0)


def early(r, probability, cut):
    base = r['base']
    out = base.copy()
    requested = np.full(len(out), np.nan)
    requested[r['ix'][probability >= cut]] = r['target'][probability >= cut]
    used = False
    goal = None
    previous = None
    starts = []
    for i, (old, candidate) in enumerate(zip(base, requested, strict=True)):
        if not np.isfinite(old) or previous != old:
            used = False
            goal = None
        previous = old
        if goal is not None and i >= until:
            goal = None
        if not used and np.isfinite(candidate):
            goal, until, used = candidate, i + LAG, True
            starts.append((i, goal))
        if goal is not None:
            out[i] = goal
    return out, starts


def followup(base, out, starts):
    # Read only after a completed simulation. This is not ground truth.
    hits, ahead = 0, 0
    for i, wanted in starts:
        after = base[i+1:i+1+LAG]
        found = np.flatnonzero(after == wanted)
        if len(found):
            hits += 1
            ahead += 1 + int(found[0])
    return dict(walks=1, warnings=len(starts), matched=hits, leadTicks=ahead,
                before=flips(base)[1], after=flips(out)[1])


def eligible(row):
    return (row['warnings'] >= 30 and 100 * row['matched'] >= 95 * row['warnings']
            and row['after'] <= row['before'])


def train():
    groups = training()
    held = {}
    summary = {c: Counter() for c in CUTS}
    for site, rows in groups.items():
        model, fingerprint = fit(groups, site)
        held[site] = dict(fit=fingerprint, walks=len(rows))
        for row in rows:
            p = prob(model, row)
            for c in CUTS:
                q, starts = early(row, p, c)
                summary[c].update(followup(row['base'], q, starts))
    valid = [c for c, row in summary.items() if eligible(row)]
    cut = max(valid, key=lambda c: (summary[c]['leadTicks'], c)) if valid else 1.01
    model, fingerprint = fit(groups)
    return model, dict(chosen=cut, full=fingerprint, held=held,
                       sweep={str(c): row for c, row in summary.items()})
