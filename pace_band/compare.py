"""Aggregate diagnostics on 8 WU training participants, leaving each person out once."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
import sklearn
from graph_walker.pace import speed
from pace_transfer.check import metric, summary
from pace_transfer.model import fit, stack
from .features import SOURCES, training, features

HERE = Path(__file__).resolve().parent


def rows(groups, avoid, variant):
    for k, group in enumerate(groups):
        if k == avoid:
            continue
        for b, extra in group:
            use = b.ok & np.isfinite(b.y) & (b.y >= 0) & (b.y < 3.) & (b.weight > 0)
            if not use.any():
                raise ValueError('empty training session')
            x = features(b, extra, variant)
            yield x[use], b.y[use], b.weight[use] * b.weight.sum() / b.weight[use].sum()


def filtered(raw, x, imu, upper):
    y = np.zeros(len(raw))
    state = 1.1
    for j, v in enumerate(raw):
        if imu[j] and x[j, 0] >= .14:
            state = .8 * state + .2 * min(upper, max(.45, v))
            y[j] = state
    return y


def checks(b, extra, raw, v):
    peaks, means = extra
    y, x, ok = b.y, b.x, b.ok
    edge = x[:, 19] == 2.6
    over = peaks[:, 0] > 2.6
    cap = means[:, 0] >= 5.
    flags = dict(edge=edge, widerOver=over, both=edge & over,
                 hitWiderCeiling=peaks[:, 0] == 4.,
                 acc05=cap, acc15=means[:, 1] >= 5.,
                 gyro05=means[:, 2] >= 5., gyro15=means[:, 3] >= 5.,
                 labelOver=y > 1.85, predictionClipped=(raw > 1.85) & (x[:, 0] >= .14),
                 predictionFloored=(raw < .45) & (x[:, 0] >= .14),
                 stopped=x[:, 0] < .14, full4s=x[:, 21] == 1.)
    values = {k: int((ok & sel).sum()) for k, sel in flags.items()}
    values['valid'] = int(ok.sum())
    values['fullEdge'] = int((ok & edge & flags['full4s']).sum())
    values['fullOver'] = int((ok & over & flags['full4s']).sum())
    buckets = {}
    for key, sel in (('atEdge', edge), ('otherFrequency', ~edge),
                     ('amplitudeCap', cap), ('belowAmplitudeCap', ~cap)):
        m = sel & ok
        buckets[key] = [int(m.sum()), float(np.sum(v[m] - y[m])),
                        float(np.sum(abs(v[m] - y[m]))), float(np.sum(y[m]))]
    return values, buckets


def aggregate(data):
    out = {}
    for kind, rows in data.items():
        counts = {key: sum(v[key] for v, _ in rows) for key in rows[0][0]}
        summary = {}
        for key in rows[0][1]:
            n, err, ae, mean = np.sum([r[key] for _, r in rows], axis=0)
            # Avoid tiny subgroups. Only descriptive aggregates leave memory.
            if n >= 100:
                summary[key] = dict(n=int(n), meanReference=round(float(mean/n), 4),
                                    bias=round(float(err/n), 4), mae=round(float(ae/n), 4))
        out[kind] = dict(sessions=len(rows), totals=counts, referenceAndError=summary)
    return out


def train():
    groups = training()
    diagnostics = defaultdict(list)
    scores = defaultdict(list)
    paired = defaultdict(list)
    n = defaultdict(int)
    for i, held in enumerate(groups):
        models = {k: fit((stack(rows(groups, i, k)),)) for k in SOURCES}
        for kind in {b.carry + '-' + b.pace for b, _ in held}:
            n[kind] += 1
        within_person = defaultdict(list)
        for b, extra in held:
            kind = b.carry + '-' + b.pace
            for key, model in models.items():
                x = features(b, extra, key)
                raw = model.predict(x)
                v = filtered(raw, x, b.imu_ok, 1.85)
                np.testing.assert_allclose(v, speed((b.t, x, None, b.imu_ok, None), model), atol=1e-12)
                if key == 'base':
                    diagnostics[kind].append(checks(b, extra, raw, v))
                for variant, estimate in ((key, v), (key + '_noUpper', filtered(raw, x, b.imu_ok, np.inf))):
                    for sec in (5, 10, 30):
                        r = metric(b.y, estimate, b.imu_ok, 4*sec, np.isfinite(b.y))
                        for label in ('all', kind):
                            scores[label, variant, sec].append(r)
                            if sec == 10 and r[0]:
                                within_person[label, variant].append(float(np.mean(abs(np.array(r[0])))))
        for (kind, name), values in within_person.items():
            paired[kind, name].append(np.mean(values) - np.mean(within_person[kind, 'base']))
    distance = {}
    for (kind, variant, sec), records in scores.items():
        target = distance.setdefault(kind, {}).setdefault(variant, {})
        target[str(sec)] = summary(records)
        if sec == 10:
            changes = np.array(paired[kind, variant])
            target['persons10'] = dict(total=len(changes), better=int((changes < -1e-9).sum()),
                                       worse=int((changes > 1e-9).sum()),
                                       deltaMAE=round(float(changes.mean()), 4) if len(changes) else None)
    digest = {name: sha256((HERE/name).read_text('utf-8').encode()).hexdigest()
              for name in ('PLAN.md', 'features.py', 'compare.py', '../pace_sources/wu.py',
                           '../pace_transfer/model.py', '../pace_transfer/check.py',
                           '../graph_walker/pace.py')}
    return dict(code=digest, versions=[np.__version__, sklearn.__version__],
                persons=dict(n), groups=aggregate(diagnostics), distance=distance)


if __name__ == '__main__':
    report = train()
    target = HERE/'train.json'
    if target.exists():
        assert json.loads(target.read_text('utf-8')) == report
    else:
        with target.open('x', encoding='utf8', newline='\n') as f:
            json.dump(report, f, indent=2, sort_keys=True)
            f.write('\n')
    print('Train only. 8 people, 73 recordings.')
    for group in ('hand-fast', 'pocket-fast', 'all'):
        print(group, {name: stats['10']['macroMAE'] for name, stats in report['distance'][group].items()})
