"""Post-replay grading against measured dots. Never fit from these labels."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from perfloc_source import height
from . import marks, raw, turns

HERE = Path(__file__).resolve().parent
CONTROL = raw.ROOT / 'perfloc_source/height.json'


def version():
    names = ('perfloc_track/turns.py', 'perfloc_track/score.py', 'perfloc_track/marks.py',
             'perfloc_track/PLAN.md', 'tracking/motion.py', 'perfloc_source/height.py',
             'perfloc_source/height.json')
    return raw.version() | {k: hashlib.sha256((raw.ROOT/k).read_bytes().replace(
        b'\r\n', b'\n')).hexdigest() for k in names}


def grade(t, pred, y):
    ms = np.rint(1000*y[:, 0])
    q = (ms[1:]-ms[0])*.001
    ix = np.searchsorted(t, q, side='right')-1
    live = ix >= 0
    live[live] &= q[live] - t[ix[live]] <= .501
    output = {}
    old = pred['base']
    base = np.zeros(len(q), dtype=bool)
    base[live] = abs(old[ix[live]] - (y[1:, 3]-y[0, 3])[live]) <= 1.
    for name, v in pred.items():
        table = height.score(t, v, ms, y[:, 3])
        err = np.full(len(q), np.nan)
        err[live] = v[ix[live]] - (y[1:, 3]-y[0, 3])[live]
        ok = abs(err) <= 1.
        if table['within_1m'] != ok.sum():
            raise ValueError('Grading mismatch')
        late = err[(q >= 600.) & np.isfinite(err)]
        output[name] = table | dict(gained=int((ok & ~base).sum()), lost=int((~ok & base).sum()),
                                    changed=int((abs(v-old) > 1.e-7).sum()),
                                    late_bias_m=round(float(np.median(late)), 3) if len(late) else None)
    return output


def collect():
    controls = json.loads(CONTROL.read_text('utf8'))
    manifest = raw.ready()
    forecasts = {}
    for task in raw.TASKS:
        for device in raw.DEVICES:
            data = raw.load(task, device)
            start = marks.start(task, device)[0]
            t, values, changes = turns.predict(data, start)
            if len(t):
                # Truncate the raw sensors at a tick. Ignore one extra output
                # emitted by the pressure control after the final packet.
                n = len(t)//2
                cutoff = round(start*1000.) + 500*n
                sub = {k: a[np.rint(a[:, 0]*1000.) <= cutoff] for k, a in data.items()}
                u, short, _ = turns.predict(sub, start)
                if len(u) < n:
                    raise ValueError('Truncated stream missing output')
                np.testing.assert_array_equal(u[:n], t[:n])
                for key in values:
                    np.testing.assert_allclose(short[key][:n], values[key][:n],
                                               rtol=0., atol=1.e-8, equal_nan=True)
            forecasts[task, device] = (t, values, start, len(data['PRES']), changes)
        print('Predicted', task, flush=True)
    reports = {}
    for (task, device), (t, values, start, count, edits) in forecasts.items():
        y = marks.labels(task, device)
        if y[0, 0] != start:
            raise ValueError('Wrong launch')
        rows = grade(t, values, y)
        if task in controls:
            for k, v in controls[task][device].items():
                if v != (count if k == 'pressure' else rows['base'][k]):
                    raise ValueError(('Historical baseline changed', task, device, k))
        reports.setdefault(task, {})[device] = dict(scores=rows, pressure=count,
                                                     fits=len(edits[0]), fits_quiet=len(edits[1]))
    if manifest != raw.ready() or len(reports) != 6 or len(forecasts) != 24:
        raise ValueError('Changed sources or incomplete observations')
    return reports


def totals(rows):
    keys = ('references', 'within_1m', 'within_1_5m', 'segments', 'right_direction',
            'missing', 'gained', 'lost')
    out = {}
    for name in rows[0]['scores']:
        c = Counter()
        for row in rows:
            c.update({k: row['scores'][name][k] for k in keys})
        out[name] = dict(c)
    return out


def main():
    src = version()
    cases = collect()
    sums = {}
    for group, keys in [('stairs', ['AS4']), ('lift', ['AS5']),
                        ('other', ['AS1','AS2','AS3','AS6']), ('all', raw.TASKS)]:
        rows = [v for task in keys for v in cases[task].values()]
        sums[group] = dict(all=totals(rows), equipped=totals([r for r in rows if r['pressure']]))
        print(group, {k: (r['within_1m'], r['within_1_5m'], r['right_direction'], r['lost'])
                      for k, r in sums[group]['equipped'].items()})
    if version() != src:
        raise ValueError('Code changed during replay')
    data = dict(source=src, tasks=cases, groups=sums)
    (HERE/'scores.json').write_text(json.dumps(data, allow_nan=False, indent=2)+'\n',
                                    encoding='utf8', newline='\n')


if __name__ == '__main__':
    main()
