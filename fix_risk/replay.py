"""Replay a Seoul fix veto through the frozen research display, without answers.

The mask affects only transferred fixes. Raw receiver packets, the original
navigation target and the entirely separate no-radio branch stay intact.
"""
from functools import lru_cache

import numpy as np
from threadpoolctl import threadpool_limits

from aihub71420 import timing
from blind_track import upper18 as u, research18
from cross_support import control
from field_timing.train import verified
from radio_shadow import streams as st, display, policy as shadow, train as fusion
from radio_shadow.survey import Survey
from route_transfer import combined, infer, field, train
from sequence_match import policy, learn, align
from signal_sequence import history as h, train as markers
from turn_arrival import outline, exterior, guard

pm, b = timing.pm, st.b


@lru_cache(maxsize=1)
def _timing():
    return timing.read('timing')


@lru_cache(maxsize=1)
def _shared():
    return dict(files=b.p.ready(), streams=st.ready(), archived=infer.frozen(),
                original=u.ctl.setup()[1], relative=u.score.verified_matches()[0],
                power=u.power.matches()['files'], markers=st.predict.ready(), seq=b.c.ready(),
                selector=fusion.ready()[1], ranking=learn.ready()[1], models=u._assets())


def prepare(site):
    if site not in b.p.YEARS:
        raise ValueError('Unknown development site')
    with threadpool_limits(limits=1):
        shared = _shared()
        rows = b.p.train(site, shared['files'])
        keys = h.channels(rows)
        points = keys, h.join([h.marker(w, keys) for w in rows])
        return dict(shared, site=site, rows=rows, atlas=Survey(rows), points=points,
                    multi=len(np.unique(points[1]['floor'])) > 1)


def _job(site, i):
    job = site, 'validation', i
    if job not in pm.jobs():
        raise ValueError('Expected a registered development walk')
    return job


def inputs(site, i):
    job = _job(site, i)
    raw = timing.load(job, 'full', _timing())
    with np.load(pm.final_file(job, 'full'), allow_pickle=False) as f:
        raw['target'] = f['target']
    with np.load(pm.cache(job, 'full'), allow_pickle=False) as f:
        raw['t'] = f['t']
    return raw


def _context(bank, job):
    if bank['site'] != job[0]:
        raise ValueError('Wrong training site')
    if bank.get('walk') == job:
        return bank['context']
    d = pm.load(pm.cache(job, 'full'))
    query = b.p.load(job, bank['files'])
    if 'mark' in query or 'z' in query:
        raise ValueError('Unexpected label in query')
    np.testing.assert_array_equal(query['t'], d['t'])
    original = u.ctl.prediction(job, bank['original'])
    masked = timing.load(job, 'none', _timing())
    np.testing.assert_array_equal(masked['active'], original['v'])
    np.testing.assert_array_equal(masked['level'], original['level'])
    ref = st.get(job, bank['streams'])
    np.testing.assert_array_equal(ref['full_v'], d['active'])
    c = dict(d=d, query=query, bands=pm.load(pm.output(job, 'full')),
             original=original, route=u.merge.align(original, 'route'),
             relative=verified(u.fit.path(job), bank['relative']),
             power=verified(u.power.path(job, 'power'), bank['power']),
             prior=infer.get(job[0], job[2], 'research', bank['archived']),
             none=ref['none'], enabled=bank['multi'] and not bool(d['pressure']),
             retrieval=b.c.load(job, 'full', bank['seq']),
             landmarks=b.evaluation.stream(bank['markers'], job, 'full'))
    if job[0] == '2022':
        origin = d['origin']
        c['plan'], _ = outline.plan(origin)
        c['anchors'] = outline.landmarks(c['plan'], [w['mark'] for w in bank['rows']], origin)
        with np.load(pm.source(job), allow_pickle=False) as f:
            c['gps'] = exterior.locate(d['t'], f['GNSS'], origin)
    bank.update(walk=job, context=c)
    return c


def _masked(fix, keep):
    keep = np.asarray(keep)
    if keep.dtype != bool or keep.shape != (len(fix),) or fix.shape != (len(fix), 4):
        raise ValueError('Expected one Boolean per timing tick')
    result = fix.copy()
    result[~keep] = np.nan
    return result


def _upper(job, c, raw, fix, models):
    d = c['d']
    goal = timing.apply(d['prior'], d['active'], raw['target'], d['take'], fix)
    screen = pm.display(d, c['bands'], goal, policy='momentum')
    # Compare equal stages. The display already smooths floor changes in
    # raw['level'] even in the absence of any station measurements.
    if 'base_levels' not in c:
        original = pm.display(d, c['bands'], raw['goal'], policy='momentum')
        c['base_levels'] = original[:,2].copy()
    np.testing.assert_array_equal(screen[:,2], c['base_levels'])
    w = dict(raw, screen=pm.corrected(job, d, screen), goal=goal, fix=fix)
    c['landing_level'] = w['screen'][:,2].copy()
    w['screen'] = u.glide(w, *u.advantage.decide(w, list(models['advantage'].values())))
    w['route'] = u.merge.display(w, c['route'])
    original, relative = c['original'], c['relative']
    w['screen'] = u.ctl.zone(w, original)
    base = u._pool(w, original, relative, models['pool'], 'single')
    alt = u._pool(w, c['power'], relative, models['pool'], 'pool')
    active = dict(w, screen=base)
    p = u.correction.score(u.correction.prepare(active, original, relative), models['value'])
    s = u.adaptive.replay(active, p, dict(baseline=base, power_pool=alt))[0]['persistent']
    # The two existing exceptions are the landing and exterior map rules.
    np.testing.assert_array_equal(s[:,2], c['landing_level'])
    if 'plan' in c:
        s = guard.alternatives(c['plan'], c['anchors'], s, d['active'], c['gps'])['propagated']
    return s


def _support(bank, c, s, v):
    # The cached retrievals depend on the sensor stream, velocity and floors,
    # never on the proposed x/y. Re-score agreement for each new display.
    if not np.array_equal(s[:, 2], c['prior']['s'][:, 2], equal_nan=True):
        if 'grid' not in bank:
            rows = bank['rows']
            bank.update(sequences=align.build(rows, range(len(rows))),
                        landmarks=markers.trained()[1], grid=field.build(rows),
                        quality=train.ready()[1])
        full, context = research18.support(bank, s, v, c['query'], 'full')
        grid = infer.rank(c['query'], v, s[:, 2], bank['grid'], bank['quality'], True)
        return full, context, grid
    r = c['retrieval']
    pred = policy.assess(s, v, r, bank['ranking'])
    a, views, _ = policy.choose(s, v, r, pred)
    x = views['strict']
    d = control.evidence(x, v, c['landmarks'], a)
    full = control.follow(x, v, d['goal'], d['trust'], blend=.7, limit=8., hold=4)
    context = dict(full_landmark=d['goal'], full_quality=d['conf'],
                   full_route=d['route'], full_score=d['quality'])
    return full, context, c['prior']


def replay(bank, site, i, inputs, keep):
    """Return an N x 3 array of research x/y/floor at 2 Hz."""
    job = _job(site, i)
    fix = _masked(inputs['fix'], keep)
    with threadpool_limits(limits=1):
        c = _context(bank, job)
        np.testing.assert_array_equal(c['d']['t'], inputs['t'])
        v = inputs['active']
        np.testing.assert_array_equal(c['d']['active'], v)
        s = _upper(job, c, inputs, fix, bank['models'])
        full, context, grid = _support(bank, c, s, v)
        decision = shadow.score(full, c['none'], v, bank['atlas'], bank['selector'])
        base = display.choose(full, v, display.read(context, decision))[0]['gentle']
        np.testing.assert_array_equal(base[:,2], s[:,2])
        c['map_level'] = s[:,2].copy()
        return combined.project(c['query'], dict(grid, s=base, v=v), 'research',
                                *bank['points'], c['enabled'])


def reference(bank, site, i):
    """Independent frozen unmodified display for bitwise verification."""
    with threadpool_limits(limits=1):
        c = _context(bank, _job(site, i))
        return combined.project(c['query'], c['prior'], 'research', *bank['points'], c['enabled'])
