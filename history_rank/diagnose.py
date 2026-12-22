"""Aggregate error audit of the frozen half-second route_transfer displays.

Only inputs() belongs to the inference side. Scoring uses all measured markers
after launch, including stale and missing outputs. No individual walk is saved.
"""
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from route_transfer import combined, evaluate as ev, infer, levels, site17
from route_transfer.train import p, digest, dump, jsonfile
from tracking.train import xy

HERE = Path(__file__).resolve().parent
MODES = ('research', 'phone', 'external')


def inputs(mode, files):
    """Yield (site, i, forecast, display) in combined.run order, without labels."""
    if mode not in MODES:
        raise ValueError('Unknown development mode')
    outside = mode == 'external'
    manifest = site17.ready() if outside else p.ready()
    for site in (site17.SITES if outside else p.YEARS):
        keys = bank = None
        multi = False
        if mode != 'phone':
            train = site17.training(site, manifest) if outside else p.train(site, manifest)
            keys = levels.h.channels(train)
            bank = levels.h.join([levels.h.marker(w, keys) for w in train])
            multi = len(np.unique(bank['floor'])) > 1
        count = len(site17.codes(site, 'validation')) if outside else infer.rec.N[site]
        if outside:
            series = site17.validation(site, manifest)
        for i in range(count):
            a = infer.get(site, i, mode, files)
            if outside:
                _, w = next(series)
                weak = not bool(w['gyro'])
            else:
                job = site, 'validation', i
                w = p.load(job, manifest) if multi else None
                with np.load(p.pm.cache(job, 'full'), allow_pickle=False) as f:
                    weak = not bool(f['pressure'])
            if w is not None:
                if {'mark', 'POSI', 'z'}.intersection(w):
                    raise ValueError('Unexpected reference in sensor query')
                np.testing.assert_array_equal(w['t'], a['t'])
            view = combined.project(w, a, mode, keys, bank, multi and weak)
            yield site, i, a, view


def version():
    names = ('history_rank/diagnose.py', 'route_transfer/combined.json',
             'tracking/train.py', 'tracking/evaluate.py', 'paired/score.py')
    return {k: digest(HERE.parent/k) for k in names}


def _dot(x, y):
    return (x*y.conjugate()).real


def motion(v, display, k, error):
    """Decompose the true residual along the past six seconds of inertial motion.

    A lag means the reference is ahead, not that sensor latency was measured.
    Projection-based speed and direction require a usable inertial displacement.
    """
    q = max(0, k-12)
    a = max(q, k-6)
    first, second = v[q+1:a+1].sum(), v[a+1:k+1].sum()
    delta = first+second
    distance = abs(v[q+1:k+1]).sum()
    speed = distance/max(.5, (k-q)*.5)
    straightness = abs(delta)/max(.01, distance)
    turn = (min(abs(first), abs(second)) >= .65 and
            _dot(first, second) < .5*abs(first)*abs(second))
    axis = delta/max(.01, abs(delta))
    along = _dot(error, axis)
    lateral = abs(_dot(error, axis*1j))
    if speed < .25:
        group = 'still'
    elif turn:
        group = 'turn'
    elif straightness < .7:
        group = 'curve'
    elif lateral >= abs(along):
        group = 'side'
    else:
        group = 'lag' if along > 0. else 'lead'
    shown = display[k]-display[q]
    slip = shown-delta
    progress = _dot(shown, axis)/max(.01, abs(delta))
    straight = group in ('lag', 'lead', 'side')
    return dict(group=group, straight=straight, speed=speed,
                slow=straight and progress < .65, fast=straight and progress > 1.35,
                slip=abs(slip) > 3., cross_slip=abs(_dot(slip, axis*1j)) > 3.,
                advance=abs(error-axis*2.) <= 5., retreat=abs(error+axis*2.) <= 5.,
                propagate=abs(error+slip) <= 5.)


def candidates(a, cum, k, display, target):
    """Carry the last eight one-second candidate sets to this tick with IMU.

    The target is used only after selection for retrospective reachability and
    top-1 hits. Positive score excludes zero-padded proposals.
    """
    j = k//2
    start = max(0, j-7)
    scores = a['score'][start:j+1]
    points = a['z'][start:j+1]+(cum[k]-cum[2*start:2*j+1:2])[:, None]
    best = np.argmax(scores, axis=1)
    idx = np.arange(len(scores)), best
    rank, weight = points[idx], scores[idx]
    present = weight > 0.
    close = (scores > 0.) & (abs(points-target) <= 5.)
    rank_close = close[idx]
    support = present & (abs(rank-rank[-1]) <= 3.)
    conflict = present & (abs(rank-display) <= 3.)
    gap = present[-1] and abs(rank[-1]-display) > 5.
    return dict(current=close[-1].any(), history=close.any(), top=rank_close[-1],
                past_top=rank_close.any(), persistent=rank_close.sum() >= 3, gap=gap,
                gap50=gap and weight[-1] > .5, gap70=gap and weight[-1] > .7,
                gap_consensus=gap and support.sum() >= 3 and not conflict.any())


def classify(a, view, y, coverage):
    """Post-replay analysis. Future visits describe delay only, never a policy."""
    t = a['t']
    xy_points = xy(y[1:], a['origin'])
    truth = xy_points[:, 0]+1j*xy_points[:, 1]
    display = view[:, 0]+1j*view[:, 1]
    cum = np.cumsum(a['v'])
    adjacent = coverage.classify(y)['adjacent']
    errors = ev.evaluate(t, view, y, a['origin'])
    indices = np.searchsorted(t, y[1:, 0], side='right')-1
    rows = []
    for j, k in enumerate(indices):
        if not np.isfinite(errors[j, 0]):
            continue
        d, floor, change = errors[j]
        actual = truth[j]
        def visit(steps):
            ticks = k+np.sign(steps)*np.arange(1, abs(steps)+1)
            valid = ticks[(ticks >= 0) & (ticks < len(t))]
            return ((abs(display[valid]-actual) <= 5.) &
                    (view[valid, 2] == y[j+1, 3])).any()
        rows.append(dict(right=bool(floor), miss=d > 5., near=5. < d <= 8., far=d > 10.,
                         changed_floor=bool(change), adjacent=adjacent[j],
                         previous_miss=(j > 0 and 5. < errors[j-1, 0] < np.inf),
                         later4=visit(8), later8=visit(16), earlier4=visit(-8), earlier8=visit(-16),
                         **motion(a['v'], display, k, actual-display[k]),
                         **candidates(a, cum, k, display[k], actual)))
    return errors, rows


def summary(rows):
    """No positions, times, marker IDs or device-level entries in the output."""
    r = {k: np.asarray([row[k] for row in rows]) for k in rows[0]}
    missed = r['right'] & r['miss']
    passed = r['right'] & ~r['miss']

    def stats(mask):
        sel = mask & missed
        return dict(available=int(mask.sum()), horizontal_misses=int((mask & r['miss']).sum()),
                    same_floor_misses=int(sel.sum()))

    def paired(mask, hit):
        return stats(mask) | dict(gains=int((mask & missed & hit).sum()),
                                  losses=int((mask & passed & ~hit).sum()))

    by = {}
    for key in ('lag', 'lead', 'side', 'turn', 'curve', 'still'):
        mask = r['group'] == key
        sel = mask & missed
        by[key] = stats(mask) | {
            name: int((r[name] & sel).sum()) for name in
            ('slow', 'fast', 'slip', 'current', 'history', 'persistent',
             'previous_miss', 'earlier4', 'earlier8', 'later4', 'later8')}
    if sum(x['same_floor_misses'] for x in by.values()) != missed.sum():
        raise ValueError('Nonexhaustive residual classes')
    tags = ('near', 'far', 'changed_floor', 'adjacent', 'previous_miss', 'straight',
            'slow', 'fast', 'slip', 'cross_slip', 'current', 'history', 'top', 'past_top',
            'persistent', 'earlier4', 'earlier8', 'later4', 'later8')
    return dict(classes=by, overlapping={k: stats(r[k]) for k in tags},
                top1_swap={k: paired(r[k], r['top']) for k in
                           ('gap', 'gap50', 'gap70', 'gap_consensus')},
                straight_counterfactual={k: paired(r['straight'], r[k]) for k in
                                         ('advance', 'retreat', 'propagate')})


def score(mode, predictions, control):
    outside = mode == 'external'
    files = site17.ready() if outside else p.ready()
    rows, all_errors = [], []
    previous = None
    for site, i, a, view in predictions:
        if site != previous:
            train = site17.training(site, files) if outside else p.train(site, files)
            coverage = ev.coverage.Coverage(train, a['origin'])
            previous = site
        errors, detail = classify(a, view, ev.truth(site, i), coverage)
        all_errors.append(errors)
        rows.extend(detail)
    scores = ev.tables(np.vstack(all_errors))
    if scores != control['scores'] or len(predictions) != control['counts']['walks']:
        raise ValueError('Different frozen display control')
    report = summary(rows)
    if len(rows)+scores['missing'] != scores['references']:
        raise ValueError('Missing references unaccounted for')
    return dict(walks=len(predictions), scores=scores, **report)


def main():
    source = version()
    control = jsonfile(combined.HERE/'combined.json')
    if combined.version() != control['source']:
        raise ValueError('Frozen sources changed')
    files = infer.frozen()
    forecasts = {mode: list(inputs(mode, files)) for mode in MODES}
    reports = {mode: score(mode, forecasts[mode], control['modes'][mode]) for mode in MODES}
    if files != infer.frozen() or source != version():
        raise ValueError('Inputs changed during diagnosis')
    dump(HERE/'diagnose.json', dict(source=source, modes=reports))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
