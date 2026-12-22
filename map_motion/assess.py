"""Paired display and candidate comparisons without interpolated test points."""
import sys
import numpy as np
from field16 import assessment, check
from uah_trial import compare
from outage.evaluate import delta
from . import inputs, compute, diagnose, MODES, HERE, stamps, stream
from .inputs import sv


def version():
    return compute.version() | stamps('diagnose.py assess.py ../field16/assessment.py '
        '../field16/check.py ../outage/evaluate.py ../trail_vote/breakdown.json ../trail_vote/vote.py')


def grade(labels, cases, distances, previous):
    rows = [(labels[i], x, age) for i, (x, age, _) in cases.items()]
    report = assessment.table(rows)
    for key in ('screens', 'scores'):
        if report[key]['prior'] != previous[key]['deferred']:
            raise ValueError('Control changed')
    d = {name:np.vstack([compare.evaluate(t, views[name], y, origin)
                        for (_, _, t, origin, y), views, _ in rows]) for name in report['scores']}
    masks = dict(near=distances <= 5., far=distances > 5., absent=distances > 500.)
    report['coverage'] = {name:{m:delta(d['prior'][take], e[take]) for m,take in masks.items()}
                          for name, e in d.items() if name != 'prior'}
    return report


def tables(group, kind, labels, radius, data, candidate, chosen):
    controls = sv.train.jsonfile(HERE/('../trail_vote/'+group+'.json'))['modes']
    old = sv.train.jsonfile(HERE/'../trail_vote/breakdown.json')[group]
    scores = {}
    audit = {}
    for mode in MODES:
        rows = {}
        for i in labels:
            a = data[i]
            x, pair = compute.results(group, kind, i, mode)
            rows[i] = dict(prior=a[mode], **x), a[mode+'_age'], {kind:pair}
        table = grade(labels, rows, radius, controls[mode])
        scores[mode] = table
        if chosen:
            report = diagnose.count(labels, rows, candidate, chosen, kind)
            if mode in old and report['old_miss']['old_candidates'] != old[mode]['failed']['any']:
                raise ValueError('Inconsistent candidate totals')
            audit[mode] = report
        if mode in ('full','sparse','none'):
            print(kind, mode, [(k,s['pass5'],s['pass3'],s['p90_m']) for k,s in table['scores'].items()])
    return dict(modes=scores, candidates=audit)


def main(group):
    src = version()
    chosen = None
    if group == 'development':
        variants = ('soft', 'blended')
    elif group == 'regression':
        from .policy import selected
        decision = selected()
        variants, chosen = (decision['kind'],), decision['view']
        src.update(stamps('policy.py choice.json'))
    else:
        raise ValueError('Unknown partition')
    ids = compute.ids(group)
    for v in variants:
        meta = sv.train.jsonfile(compute.meta(group,v))
        if meta['source'] != compute.version() or set(meta['files']) != {
                compute.path(i,m,v).name for i in ids for m in MODES}:
            raise ValueError('Predict all tracks first')
    data = {i:inputs.load(i) for i in ids}
    labels = assessment.labels(group)
    if tuple(labels) != ids:
        raise ValueError('Changed label order')
    for i in ids:
        np.testing.assert_array_equal(data[i]['t'], labels[i][2])
    radius = check.survey_range(labels)
    candidate = {i: diagnose.baseline(i) for i in ids} if chosen else {}
    result = {v:tables(group,v,labels,radius,data,candidate,chosen) for v in variants}
    if stamps(' '.join(src)) != src:
        raise ValueError('Changed during scoring')
    sv.train.dump(HERE/(group+'.json'), dict(source=src, tables=result))


if __name__ == '__main__':
    main(sys.argv[1])
