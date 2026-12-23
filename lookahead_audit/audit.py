"""Counterfactual horizontal positions. No truth, resets or interpolation in predict()."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODES = ('research', 'phone')
LAGS = (1, 2, 4, 8, 12)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def version():
    names = ('__init__.py PLAN.md audit.py ../segment_motion/evaluation.py '
             '../segment_motion/prepare.py ../segment_motion/streams.json '
             '../segment_motion/cache.py ../segment_motion/input-phone.json '
             '../segment_motion/results-research.json ../segment_motion/results-phone.json '
             '../route_transfer/evaluate.py ../tracking/evaluate.py ../tracking/motion.py '
             '../tracking/filter.py ../paired/score.py')
    return {name: sha256((HERE/name).read_bytes()).hexdigest() for name in names.split()}


def predict(t, previous, v):
    """Use only a fixed earlier display and the increments ending after it."""
    t = np.asarray(t, float)
    p = np.asarray(previous, float)
    v = np.asarray(v, complex)
    n = len(t)
    require(n > 0 and t.shape == v.shape == (n,) and p.shape == (n, 3), 'Unexpected shape')
    require(np.isfinite(t).all() and (np.diff(t) > 0).all(), 'Clock must increase')
    valid = np.isfinite(p).all(axis=1) & np.isfinite(v)
    connected = (valid[1:] & valid[:-1] & (p[1:, 2] == p[:-1, 2])
                 & (abs(np.diff(t) - .5) <= 1.e-6))
    ticks = np.arange(n)
    starts = np.maximum.accumulate(np.where(np.r_[True, ~connected], ticks, 0))
    displacement = np.cumsum(np.where(np.isfinite(v), v, 0j))
    pred, available = {}, {}
    for lag in LAGS:
        # v[i] ends at i. v[anchor] must never be counted a second time.
        idx = np.flatnonzero((ticks - starts) >= 2*lag)
        anchor = idx - 2*lag
        delta = displacement[idx] - displacement[anchor]
        path = p.copy()
        path[idx, :2] = p[anchor, :2] + np.c_[delta.real, delta.imag]
        pred[lag] = path
        available[lag] = ticks - starts >= 2*lag
    return pred, available


def forecast(mode, src):
    require(mode in MODES, 'Development only')
    records = {}
    ticks = 0
    for site, i, a, _, previous, origin in src.inputs(mode):
        require(site in ('2018', '2019', '2020', '2022', '2025')
                and (site, i) not in records, 'Unexpected development walk')
        t, v = a['t'], a['v']
        ticks += len(t)
        positions, usable = predict(t, previous, v)
        cut = len(t)//2
        early, masks = predict(t[:cut], previous[:cut], v[:cut])
        for lag in LAGS:
            np.testing.assert_array_equal(early[lag], positions[lag][:cut])
            np.testing.assert_array_equal(masks[lag], usable[lag][:cut])
        records[site, i] = t, origin, {0: previous, **positions}, usable
    require(len(records) == 63 and ticks == 56533, 'Incomplete timeline')
    return records


def score(records, ev):
    # Only after all displays for both modes are frozen, pair markers by walk.
    keys = list(records['research'])
    require(set(keys) == set(records['phone']), 'Unpaired walks')
    rows = {k: [] for k in MODES}
    coverage = {k: [] for k in MODES}
    multi = []
    for key in keys:
        truth = ev.truth(*key)
        changes = np.diff(truth[:, 3]) != 0
        multi.extend([bool(changes.any())]*len(changes))
        for mode in MODES:
            t, origin, paths, eligible = records[mode][key]
            pos = t.searchsorted(truth[1:, 0], side='right') - 1
            require((pos >= 0).all() and (truth[1:, 0]-t[pos] <= .501).all(), 'Marker outside display')
            rows[mode].append(np.stack([ev.evaluate(t, paths[lag], truth, origin)
                                        for lag in (0, *LAGS)], axis=1))
            coverage[mode].append(np.column_stack([eligible[lag][pos] for lag in LAGS]))
    return ({k: np.vstack(x) for k, x in rows.items()},
            {k: np.vstack(x) for k, x in coverage.items()}, np.array(multi))


def count(mask):
    return int(mask.sum())


def summarize(rows, usable):
    """Each transition at 3 or 5 metres must start from the same unmodified display."""
    d = rows[:, :, 0]
    same = rows[:, :, 1].astype(bool)
    require(np.isfinite(d).all() and (same == same[:, :1]).all(), 'Missing or changed floor')
    require(np.all(usable | (d[:, 1:] == d[:, :1])), 'Fallback moved')
    summary = dict(n=len(d), floor=count(same[:, 0]), windows={})
    for radius in (3, 5):
        success = (d <= radius) & same
        prior, new = success[:, 0], success[:, 1:]
        gain, loss = ~prior[:, None] & new, prior[:, None] & ~new
        summary[str(radius)] = dict(previous=count(prior), gain_any=count(gain.any(1)),
                                    loss_any=count(loss.any(1)), gain_all=count(gain.all(1)),
                                    loss_all=count(loss.all(1)))
        for j, lag in enumerate(LAGS):
            win = summary['windows'].setdefault(str(lag), dict(eligible=count(usable[:, j])))
            gained, lost = count(gain[:, j]), count(loss[:, j])
            win[str(radius)] = dict(hits=count(new[:, j]), gain=gained, loss=lost, net=gained-lost)
            require(count(prior)+gained-lost == count(new[:, j]), 'Unbalanced changes')
    return summary


def diagnose(rows, usable, multi, src):
    research = rows['research'][:, 0, :]
    changed = research[:, 2] == 1
    target = multi & (research[:, 1] == 1) & (research[:, 0] > 5)
    require((len(multi), count(multi), count(target), count(changed)) == (691, 475, 22, 98),
            'Different research markers')
    groups = dict(all=np.ones(len(multi), bool), multi=multi, single=~multi, changed=changed,
                  research_xy22=target)
    modes = {}
    for mode in MODES:
        matrix = rows[mode]
        ref = src.read('results-'+mode)
        require(src.ev.tables(matrix[:, 0]) == ref['scores']['previous'] and
                np.all(matrix[:, :, 2] == changed[:, None]), 'Different previous display or timing')
        modes[mode] = {k: summarize(matrix[mask], usable[mode][mask]) for k, mask in groups.items()}
    return modes


def main():
    from segment_motion import evaluation as src
    from threadpoolctl import threadpool_limits
    source = version()
    with threadpool_limits(limits=1):
        records = {k: forecast(k, src) for k in MODES}
        modes = diagnose(*score(records, src.ev), src)
    require(source == version(), 'Inputs changed')
    doc = dict(source=source, walks=63, ticks=56533, prefix_checks=126, modes=modes)
    out = HERE/'aggregate.json'
    if out.exists():
        require(doc == json.loads(out.read_text('utf8')), 'Result changed')
    else:
        with out.open('x', encoding='utf8', newline='\n') as stream:
            json.dump(doc, stream, indent=2, allow_nan=False)
            stream.write('\n')
    for mode, groups in modes.items():
        for name, row in groups.items():
            print(mode, name, row['5'], [(w['eligible'], w['5']['gain'], w['5']['loss'])
                                          for w in row['windows'].values()])


if __name__ == '__main__':
    main()
