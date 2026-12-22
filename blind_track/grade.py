"""Independent, data-free scoring of frozen displays at measured checkpoints.

Only the first marker is given to the tracker. Each subsequent marker is scored
at its own time, with no interpolation or look-ahead. A missing display is a
failure on every criterion. The start-only comparator always reports the known
launch point, even if the tracker provides no updates.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True, repr=False)
class _Walk:
    """Scoring scratch space. No coordinates, device IDs or timestamps."""
    site: str
    masks: dict
    errors: dict


def _xy(y, origin):
    scale = [111320. * np.cos(np.deg2rad(origin[0])), 111320.]
    return (y[:, [2, 1]] - origin[::-1]) * scale


def _gap(times, gnss):
    # A fix must already have arrived, with reported accuracy in (0, 50] m.
    ok = np.isfinite(gnss).all(1) & (gnss[:, 3] > 0.) & (gnss[:, 3] <= 50.)
    stamps = np.sort(gnss[ok, 0])
    if not len(stamps):
        return np.ones(len(times), dtype=bool)
    i = stamps.searchsorted(times, side='right') - 1
    return (i < 0) | (times - stamps[i] > 30.)


def compute(t, base, view, origin, start, y, gnss, site, gyro, pressure):
    """Score a single walk. Call summarize on the complete list before export."""
    t, base, view, origin, start, y, gnss = (
        np.asarray(a, dtype=float) for a in (t, base, view, origin, start, y, gnss))
    if (t.ndim != 1 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0.)
            or base.shape != (len(t), 3) or view.shape != base.shape):
        raise ValueError('Expected two displays on a shared, increasing clock')
    if (origin.shape != (2,) or not np.isfinite(origin).all() or y.ndim != 2 or y.shape[1] != 4
            or len(y) < 2 or not np.isfinite(y).all() or np.any(np.diff(y[:, 0]) <= 0.)
            or not np.array_equal(start, y[0])):
        raise ValueError('Expected a known launch followed by ordered measured markers')
    if (gnss.ndim != 2 or gnss.shape[1] != 4
            or not all(isinstance(x, (bool, np.bool_)) for x in (gyro, pressure))):
        raise ValueError('Expected GNSS rows and sensor presence flags')

    times, floors = y[1:, 0], y[1:, 3]
    xy = _xy(y, origin)
    change = np.diff(y[:, 3]) != 0.
    gap = _gap(times, gnss)
    masks = dict(change=change, below=floors < 0., gap30=gap, recent30=~gap)
    for key, flag in (('weak_device', not gyro), ('strong_device', gyro),
                      ('pressure', pressure), ('no_pressure', not pressure),
                      ('multi_level', change.any()), ('single_level', not change.any())):
        masks[key] = np.full(len(times), flag, dtype=bool)
    if not isinstance(site, str) or not site or site in masks:
        raise ValueError('Expected a distinct site name')

    # Never fall back to an earlier good display if the actual latest tick was missing.
    i = t.searchsorted(times, side='right') - 1
    fresh = i >= 0
    fresh[fresh] &= times[fresh] <= t[i[fresh]] + .501
    errors = {'start': (np.linalg.norm(xy[1:] - xy[0], axis=1), floors == start[3])}
    for name, path in (('before', base), ('after', view)):
        d = np.full(len(times), np.inf)
        same = np.zeros(len(times), bool)
        use = fresh.copy()
        use[fresh] &= np.isfinite(path[i[fresh]]).all(axis=1)
        pred = path[i[use]]
        d[use] = np.linalg.norm(pred[:, :2] - xy[1:][use], axis=1)
        same[use] = pred[:, 2] == floors[use]
        errors[name] = d, same
    return _Walk(site, masks, errors)


def _summary(walks, name):
    def mask(w):
        if name in w.masks:
            return w.masks[name]
        return np.full(len(w.masks['change']), name is None or w.site == name, bool)

    selected = [mask(w) for w in walks]
    keep = np.concatenate(selected)
    lengths = np.array([int(m.sum()) for m in selected])
    sizes = lengths[lengths > 0]
    ids = np.repeat(np.arange(len(sizes)), sizes)
    change = np.concatenate([w.masks['change'] for w in walks])[keep]
    n = len(change)

    def per_walk(hit):
        return np.bincount(ids[hit], minlength=len(sizes))

    scores, equal, successes = {}, {}, {}
    for key in ('start', 'before', 'after'):
        d, floor = (np.concatenate([w.errors[key][j] for w in walks])[keep] for j in (0, 1))
        found = np.isfinite(d)
        close = d <= 5.
        good = close & floor
        near = (d <= 3.) & floor
        successes[key] = {'3': near, '5': good}
        # Counts and rounded rates match paired.score.tables. first_floor is
        # correct floor at the first measured point after each observed change.
        row = dict(references=n, pass3=int(near.sum()), pass5=int(good.sum()),
                   floor_count=int(floor.sum()), xy_count=int(close.sum()),
                   wrong_xy_only=int((floor & ~close).sum()),
                   wrong_floor_only=int((~floor & close).sum()),
                   wrong_both=int((~floor & ~close & found).sum()),
                   missing=int((~found).sum()), level_changes=int(change.sum()),
                   first_floor=int((change & floor).sum()),
                   changes_joint=int((change & good).sum()),
                   median_m=round(float(np.median(d[found])), 3) if found.any() else None,
                   p90_m=round(float(np.percentile(d[found], 90)), 3) if found.any() else None)
        row.update(joint=row['pass5'], no_fix=row['missing'])
        scores[key] = row
        equal[key] = {}
        for metric, hit in (('joint_pct', good), ('joint_3m_pct', near),
                            ('floor_pct', floor), ('horizontal_5m_pct', close)):
            row[metric] = round(100.*float(hit.mean()), 2) if n else None
            equal[key][metric] = round(100.*float((per_walk(hit) / sizes).mean()), 4) if n else None

    paired = {}
    for radius in ('3', '5'):
        old, new = successes['before'][radius], successes['after'][radius]
        gain, loss = int((new & ~old).sum()), int((old & ~new).sum())
        diff = per_walk(new) - per_walk(old)
        paired[radius] = dict(gain=gain, loss=loss, delta_pp=round(100.*(gain-loss)/n, 4) if n else None,
                              better_walks=int((diff > 0).sum()), worse_walks=int((diff < 0).sum()),
                              equal_walks=int((diff == 0).sum()))
    return dict(walks=len(sizes), scores=scores, equal_walk=equal, paired=paired)


def summarize(data):
    """Produce JSON-ready aggregates. Groups overlap. Never average rounded rates.

    Group denominators include only walks with a non-start marker in the group.
    Missing estimates remain in the denominator. Rates of empty groups are null.
    """
    walks = list(data)
    if not walks:
        raise ValueError('No scored walks')
    names = sorted(set(w.site for w in walks) | set(walks[0].masks))
    return dict(_summary(walks, None), groups={name: _summary(walks, name) for name in names})
