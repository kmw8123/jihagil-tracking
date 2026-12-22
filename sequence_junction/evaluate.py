"""Frozen-ranker paired replay. Save aggregate metrics only after source and score checks."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from sequence_match import collect as c, diagnose, evaluate as baseline, features, learn, policy
from signal_sequence import evaluate as e
from turn_arrival import evaluate as turn
from wall_field import diagnose as wall
from . import collect as j
from .collect import p

MODES = ('full', 'fast')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode('utf8')).hexdigest()


def source():
    return dict(baseline=digest(baseline.version()), retrieval=digest(j.source()),
                weights=p.hashfile(learn.WEIGHTS), prior=p.hashfile(c.HERE / 'metrics.json'),
                **{mod.__name__: p.hashfile(Path(mod.__file__)) for mod in (diagnose, turn, wall, p.c.ctl)},
                evaluator=p.hashfile(j.HERE / 'evaluate.py'))


def predict(s, v, old, new, stored, models):
    values = policy.assess(s, v, old, models)
    for k in values:
        np.testing.assert_array_equal(values[k], stored[k])
    ref, views, d = policy.choose(s, v, old, stored)
    a, b, z = policy.choose(s, v, new, policy.assess(s, v, new, models))
    n = len(s) // 2
    short = {k: x[:(n+1)//2] for k, x in new.items()}
    x, y, diag = policy.choose(s[:n], v[:n], short, policy.assess(s[:n], v[:n], short, models))
    e.prefix(b, z, y, diag, n)
    e.prefix(a, {}, x, {}, n)
    screens = dict(original=s, baseline=views['strict'], junction=b['strict'])
    for screen in screens.values():
        np.testing.assert_array_equal(screen[:, 2], s[:, 2])
        if (not np.isfinite(screen).all()
                or np.max(abs(np.diff(features.xy(screen)))) > 1.50001):
            raise ValueError('Display bounds')
    tick = np.arange(0, len(s), 2)
    counts = Counter(ticks=len(s), checks=1, requests_before=int(d['strict'][tick].sum()),
                     requests_after=int(z['strict'][tick].sum()),
                     ticks_changed=int((abs(features.xy(b['strict'] - views['strict'])) > 1.e-6).sum()))
    return screens, dict(baseline=(ref, d), junction=(a, z)), counts


def audit(table, traces, i, truth, mask):
    before, after = table['baseline'], table['junction']
    delta = before[:, 6] - after[:, 6]
    out = Counter(marks=int(mask.sum()), closer=int((mask & (delta > 1.e-6)).sum()),
                  farther=int((mask & (delta < -1.e-6)).sum()))
    for name, (q, d) in traces.items():
        t = table[name]
        same = t[:, 2].astype(bool)
        near = (abs(q['z'][i] - truth[:, None]) <= 5.) & q['valid'][i] & same[:, None]
        for key, valid in dict(pass3=t[:, 0].astype(bool), pass5=t[:, 1].astype(bool),
                               pool=near.any(1), raw=near[:, 0],
                               quality=(abs(d['first'][i] - truth) <= 5.) & same & (d['peak'][i] > 0),
                               gain_candidate=(abs(d['goal'][i] - truth) <= 5.) & same & (d['conf'][i] > 0),
                               strict_at_tick=d['strict'][i] & (i % 2 == 0)).items():
            out[name + '_' + key] = int((mask & valid).sum())
    return out


def validate(scores, ref):
    for name, prior in [('original', ref['baseline']), ('baseline', ref['strict'])]:
        for k, v in prior.items():
            if k != 'vs_baseline' and scores[name][k] != v:
                raise ValueError(f'Baseline drift in {k}')
    if (scores['baseline']['pass5'] != 650 or scores['junction']['references'] != 691
            or scores['junction']['floor_count'] != scores['baseline']['floor_count']):
        raise ValueError('Different analysis sample')


def main():
    src = source()
    reference = json.loads((c.HERE / 'metrics.json').read_text('utf8'))
    prior, cache, model = c.ready(), j.ready(), diagnose.output()
    _, models = learn.ready()
    files = p.c.load('control')['files']
    rows = {m: [] for m in MODES}
    counts = {m: Counter() for m in MODES}
    groups = {m: {} for m in MODES}
    motion = {m: {} for m in MODES}
    changes = {m: {} for m in MODES}
    for index, job in enumerate(p.pm.jobs()):
        w = p.c.inputs(job, files)
        old = c.load(job, 'full', prior)
        new = p.c.verified(j.path(job), cache['files'])
        outputs = {}
        for m in MODES:
            s, v = w[m], w['v'][p.c.MODES.index(m)]
            views, traces, n = predict(s, v, old, new, diagnose.load(job, m, model), models)
            turn.measure(dict(screen=s, active=v), views, motion[m], changes[m])
            counts[m].update(n)
            outputs[m] = views, traces
        # Only here can any validation position label enter. No query or DP state is reused.
        with np.load(p.pm.source(job), allow_pickle=False) as raw:
            y = raw['POSI']
        i, truth = p.pm.clock(w, y)
        for m in MODES:
            rows[m].append(p.c.ctl.score_walk(job, w, outputs[m][0]))
        original = rows['fast'][-1][1]['original']
        fixed = e.previous_cases(w['fast'], i, truth, dict(baseline=original)) == 'neither'
        masks = dict(all=np.ones(len(i), bool), original_fast_neither=fixed,
                     full_window=fixed & (i >= 10) & (i + 10 < len(w['fast'])))
        for m in MODES:
            for name, mask in masks.items():
                groups[m].setdefault(name, Counter()).update(
                    audit(rows[m][-1][1], outputs[m][1], i, truth, mask))
        if (index + 1) % 20 == 0:
            print('walks', index + 1, flush=True)
    out = dict(source=src, retrieval=cache['counts'], modes={})
    for m in MODES:
        scores = p.c.ctl.summary(rows[m])
        validate(scores, reference['modes'][m]['scores'])
        if (groups[m]['original_fast_neither']['marks'] != 21 or counts[m]['checks'] != 63
                or any(cn['changed_ticks'] for cn in changes[m].values())):
            raise ValueError('Unexpected subgroup, replay count or floor difference')
        for stat in motion[m].values():
            stat['ratio'] = round(stat.pop('distance') / stat.pop('imu'), 6)
        out['modes'][m] = dict(scores=scores, counts=counts[m], groups=groups[m], motion=motion[m])
        print(m, scores['junction'], groups[m]['original_fast_neither'], flush=True)
    if src != source():
        raise ValueError('Input drift')
    (j.HERE / 'metrics.json').write_text(json.dumps(out, indent=2, allow_nan=False) + '\n',
                                        'utf8', newline='\n')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
