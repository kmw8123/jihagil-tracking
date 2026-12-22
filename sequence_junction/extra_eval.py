"""Paired evaluation with an unchanged primary strict scorer. Aggregate output only."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from sequence_match import collect as c, diagnose, features, learn
from signal_sequence import evaluate as e
from turn_arrival import evaluate as turn
from . import collect as j, evaluate as previous, extra
from .collect import p


def version():
    return dict(prior=previous.source(), aggregate=p.hashfile(j.HERE / 'metrics.json'),
                **{f: p.hashfile(j.HERE / f) for f in ('extra.py', 'extra_eval.py', 'EXTRA_PLAN.md')})


def predict(s, v, old, new, primary, models):
    screens, masks, banks = extra.replay(s, v, old, new, primary, models)
    n = len(s) // 2
    def part(packet):
        return {k: x[:(n+1)//2] for k, x in packet.items()}
    a, b, _ = extra.replay(s[:n], v[:n], part(old), part(new), part(primary), models)
    e.prefix(screens, masks, a, b, n)
    for screen in screens.values():
        np.testing.assert_array_equal(screen[:, 2], s[:, 2])
        if (not np.isfinite(screen).all()
                or np.max(abs(np.diff(features.xy(screen)))) > 1.50001):
            raise ValueError('Display bounds')
    if (masks['fallback'] & masks['primary']).any():
        raise ValueError('An original request was displaced')
    changed = {k: int((abs(features.xy(screens[k] - screens['baseline'])) > 1.e-6).sum())
               for k in ('fallback', 'higher')}
    stats = Counter(walks=1, ticks=len(s), primary=int(masks['primary'].sum()),
                    fallback=int(masks['fallback'].sum()), higher=int(masks['higher'].sum()),
                    changed_fallback=changed['fallback'], changed_higher=changed['higher'],
                    slots=int((old['score'] > 0).sum()), added=int(extra.new_slots(old, new).sum()))
    return screens, banks, stats


def tally(i, truth, table, banks, mask):
    out = Counter(marks=int(mask.sum()))
    floor = table['baseline'][:, 2].astype(bool)
    near = {k: (a['valid'][i] & (abs(a['z'][i] - truth[:, None]) <= 5.)).any(1) & floor
            for k, a in banks.items()}
    out['pool'] = int((near['baseline'] & mask).sum())
    out['union'] = int(((near['baseline'] | near['extra']) & mask).sum())
    out['extra_only'] = int((~near['baseline'] & near['extra'] & mask).sum())
    for k, t in table.items():
        delta = table['baseline'][:, 6] - t[:, 6]
        out[k + '_5'] = int((mask & t[:, 1].astype(bool)).sum())
        out[k + '_3'] = int((mask & t[:, 0].astype(bool)).sum())
        out[k + '_closer'] = int((mask & (delta > 1.e-6)).sum())
        out[k + '_farther'] = int((mask & (delta < -1.e-6)).sum())
    return out


def main():
    src = version()
    prior = json.loads((j.HERE / 'metrics.json').read_text('utf8'))
    if prior['source'] != src['prior']:
        raise ValueError('Changed earlier evaluation')
    oldmeta, cache, scores = c.ready(), j.ready(), diagnose.output()
    _, models = learn.ready()
    files = p.c.load('control')['files']
    modes = previous.MODES
    rows = {m: [] for m in modes}
    report = {m: dict(counts=Counter(), all=Counter(), neither=Counter(), motion={}) for m in modes}
    changes = {m: {} for m in modes}
    for index, job in enumerate(p.pm.jobs()):
        w = p.c.inputs(job, files)
        old = c.load(job, 'full', oldmeta)
        new = p.c.verified(j.path(job), cache['files'])
        outputs = {}
        for m in modes:
            s, v = w[m], w['v'][p.c.MODES.index(m)]
            views, banks, stats = predict(s, v, old, new, diagnose.load(job, m, scores), models)
            turn.measure(dict(screen=s, active=v), views, report[m]['motion'], changes[m])
            outputs[m] = views, banks
            report[m]['counts'].update(stats)
        with np.load(p.pm.source(job), allow_pickle=False) as raw:
            y = raw['POSI']
        i, truth = p.pm.clock(w, y)
        _, original = p.c.ctl.score_walk(job, w, dict(baseline=w['fast']))
        neither = e.previous_cases(w['fast'], i, truth, original) == 'neither'
        for m, (screens, banks) in outputs.items():
            record = p.c.ctl.score_walk(job, w, screens)
            rows[m].append(record)
            report[m]['all'].update(tally(i, truth, record[1], banks, np.ones(len(i), bool)))
            report[m]['neither'].update(tally(i, truth, record[1], banks, neither))
        if (index + 1) % 20 == 0:
            print('walks', index + 1, flush=True)
    for m, block in report.items():
        scores = block['scores'] = p.c.ctl.summary(rows[m])
        if (scores['baseline'] != prior['modes'][m]['scores']['baseline']
                or block['counts']['walks'] != 63 or block['neither']['marks'] != 21
                or block['all']['marks'] != 691 or any(a['changed_ticks'] for a in changes[m].values())):
            raise ValueError('Baseline or evaluation mismatch')
        for stat in block['motion'].values():
            stat['ratio'] = round(stat.pop('distance') / stat.pop('imu'), 6)
        print(m, block['counts'], block['all'], block['neither'], flush=True)
    if version() != src:
        raise ValueError('Input drift')
    out = dict(source=src, modes=report)
    (j.HERE / 'extra_metrics.json').write_text(json.dumps(out, indent=2, allow_nan=False)
                                                + '\n', 'utf8', newline='\n')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
