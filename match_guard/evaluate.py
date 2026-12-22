"""Report every screen and all labelled post-launch markers, including misses."""
from concurrent.futures import ProcessPoolExecutor
import sys
from types import SimpleNamespace
import numpy as np
from threadpoolctl import threadpool_limits
from uah_trial import compare
from field16 import assessment, prepare, predict as old, stress, check
from outage import evaluate, replay
from . import HERE, sv, stamps, guard, options, predict


def version():
    return predict.version() | stamps('evaluate.py guard.py options.py select.py ../field16/stability.json '
            '../field16/assessment.py ../field16/check.py ../field16/memory.py ../field16/predict.py '
            '../field16/stress.py ../outage/evaluate.py ../uah_trial/compare.py ../paired/score.py')


def produce(i):
    with threadpool_limits(limits=1):
        a = prepare.load(i) | stress.load(i)
        d = predict.dataset(i)
        bank = SimpleNamespace(z=d['atlas'], floor=d['floor'])
        index = guard.atlas(bank)
        previous = old.load(i)
        hits = options.candidates(d)
        hits['memory'] = previous['field_z'], previous['field_p']
        levels = a['none'][:, 2]
        velocity = a['velocity']
        groups = options.matches(hits, levels, velocity)
        out = {}
        for mode in check.MODES:
            original, age = a[mode], a[mode+'_age']
            np.testing.assert_array_equal(original[:, 2], levels)
            views = options.generate(index, groups, original, age, velocity)
            out[mode] = views, age
        # These candidates are permitted only for retrospective retrieval stats.
        return out, hits


def score(group, runs):
    labels = assessment.labels(group)
    radius = check.survey_range(labels)
    control = sv.train.jsonfile(HERE/'../field16/stability.json')[group]
    retrieval = {}
    for k in next(iter(runs.values()))[1]:
        rows = []
        for i, row in labels.items():
            z, p = runs[i][1][k]
            rows.append(assessment.retrieval(row, prepare.load(i), dict(m_z=z, m_p=p), 'm'))
        retrieval[k] = assessment.retrieval_table(rows)
    tables = {}
    for mode in check.MODES:
        rows = [(row, *runs[i][0][mode]) for i, row in labels.items()]
        report = assessment.checked(group, mode, rows)
        for part in ('screens', 'scores'):
            if report[part]['memory'] != control[mode][part]['memory']:
                raise ValueError('Previous magnetic control changed')
        data = {k: np.vstack([compare.evaluate(t, p[k], y, origin)
                for (_, _, t, origin, y), p, _ in rows]) for k in report['scores']}
        masks = dict(near=radius <= 5., far=radius > 5., absent=radius > 500.)
        report['coverage'] = {k: {m: evaluate.delta(data['prior'][mask], data[k][mask])
                                for m, mask in masks.items()} for k in options.METHODS}
        # Compare each policy directly with the previous magnetic model too.
        report['vs_memory'] = {k: {m: evaluate.delta(data['memory'][mask], data[k][mask])
                        for m, mask in dict(masks, all=radius >= 0).items()} for k in report['scores']}
        tables[mode] = report
    return dict(modes=tables, retrieval=retrieval)


def main(group):
    if group not in ('development', 'regression'):
        raise ValueError('Unknown group')
    src = version()
    if group == 'regression':
        from .select import checked
        print('Selected in development', checked(), flush=True)
        src.update(stamps('choice.json'))
    ids = replay.ids(group)
    with ProcessPoolExecutor(max_workers=3) as pool:
        out = dict(zip(ids, pool.map(produce, ids), strict=True))
    report = score(group, out)
    if src != stamps(' '.join(src)):
        raise ValueError('Evaluation changed')
    sv.train.dump(HERE/(group+'.json'), dict(source=src, **report))


if __name__ == '__main__':
    main(sys.argv[1])
