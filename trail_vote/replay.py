"""Direct comparison with both previously published trackers."""
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
import sys
import numpy as np
from threadpoolctl import threadpool_limits
from field16 import memory, assessment, prepare, stress, check
from field16.prepare import sv
from outage import replay, evaluate
from match_guard import guard, predict
from uah_trial import compare
from . import HERE, observations, vote, stamps, handoff


def version():
    return observations.version() | stamps('replay.py handoff.py vote.py ../match_guard/guard.py '
                   '../field16/assessment.py ../field16/stress.py ../outage/evaluate.py '
                   '../match_guard/development.json ../match_guard/regression.json')


def controls(d, index, original, age, v):
    cross = d['cross_pos'], d['cross_power']
    base = guard.render(index, original, age, v, cross, True)
    m = memory.render(original, age, v, d['memory_pos'], d['memory_power'])
    return dict(prior=original, memory=m, cross_guard=base)


def generate(i):
    with threadpool_limits(limits=1):
        a = prepare.load(i) | stress.load(i)
        d = observations.load(i)
        raw = predict.dataset(i)
        index = guard.atlas(SimpleNamespace(z=raw['atlas'], floor=raw['floor']))
        v = a['velocity']
        tracks = vote.hypotheses(d, a['none'][:, 2], v, a['turn'])
        out = {}
        for mode in check.MODES:
            view, age = a[mode], a[mode+'_age']
            np.testing.assert_array_equal(view[:, 2], a['none'][:, 2])
            variants = controls(d, index, view, age, v)
            for k in vote.NAMES:
                variants[k] = vote.render(view, age, v, tracks[k])
            for k in handoff.MODES:
                variants[k] = handoff.render(k, variants['cross_guard'], age, v, tracks)
            out[mode] = variants, age
        print(i, len(v), flush=True)
        return out


def grade(group, results):
    labels = assessment.labels(group)
    old = sv.train.jsonfile(HERE/('../match_guard/'+group+'.json'))['modes']
    radius = check.survey_range(labels)
    tables = {}
    for mode in check.MODES:
        rows = [(label, *results[i][mode]) for i, label in labels.items()]
        table = assessment.table(rows)
        for key in ('scores', 'screens'):
            for name in ('prior', 'memory', 'cross_guard'):
                if table[key][name] != old[mode][key][name]:
                    raise ValueError('Baseline changed')
        errors = {k: np.vstack([compare.evaluate(t, p[k], y, origin)
                  for (_, _, t, origin, y), p, _ in rows]) for k in table['scores']}
        masks = dict(near=radius <= 5., far=radius > 5., absent=radius > 500.)
        table['coverage'] = {k: {m: evaluate.delta(errors['prior'][take], e[take])
                             for m, take in masks.items()} for k, e in errors.items() if k != 'prior'}
        table['vs_cross'] = assessment.table(rows, base='cross_guard')['paired']
        table['vs_memory'] = {k: evaluate.delta(errors['memory'], e) for k, e in errors.items()}
        print(group, mode, [(k, s['pass3'], s['pass5'], s['p90_m'], table['screens'][k]['reverse_1'])
                           for k, s in table['scores'].items()], flush=True)
        tables[mode] = table
    return tables


def main(group):
    src = version()
    if group == 'regression':
        from .policy import selected
        print('Selected', selected())
        src.update(stamps('choice.json'))
    ids = replay.ids(group)
    with ProcessPoolExecutor(max_workers=3) as pool:
        out = dict(zip(ids, pool.map(generate, ids), strict=True))
    report = grade(group, out)
    if src != stamps(' '.join(src)):
        raise ValueError('Source changed')
    sv.train.dump(HERE/(group+'.json'), dict(source=src, modes=report))


if __name__ == '__main__':
    main(sys.argv[1])
