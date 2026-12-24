"""Optical-label coverage only. No training or model accuracy measurement."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from carry_cap.records import require, walks

HERE = Path(__file__).resolve().parent
BASE = HERE/'../carry_horizon/aggregate.json'
OUT = HERE/'aggregate.json'
GROUPS = ('hand_walk','pocket_walk','hand_run','pocket_run')
REGIMES = {'straight5': (5., .90), 'loose5': (5., .80),
           'any5': (5., 0.), 'straight3': (3., .90)}


def source():
    names = ('PLAN.md study.py ../carry_cap/records.py ../axis_carry/study.py '
             '../carry/fetch.py ../carry_heading/training.py ../carry_horizon/model.py '
             '../carry_horizon/study.py ../carry_horizon/aggregate.json').split()
    return {name: sha256((HERE/name).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
            for name in names}


def launch(z, ok):
    # Match carry_heading.training.reference without importing the training pipeline.
    pair = ok[:2*(len(ok)//2)].reshape(-1, 2).all(1)
    hits = np.flatnonzero(pair & (np.abs(np.diff(z[::2])) >= .5)
                          & (np.arange(len(pair)) >= 1))
    require(len(hits) > 0, 'No launch')
    return 2*(int(hits[0])+1)


def continuity(w, ok, jumps):
    good = np.flatnonzero(w.valid & np.isfinite(w.xy).all(1))
    ticks = np.arange(len(ok)+1)*.5
    sample = np.searchsorted(w.t[good], ticks, side='right')-1
    discontinuity = (np.diff(good) > 1) | (np.diff(w.t[good]) > .0500001)
    bad = np.diff(np.r_[0, discontinuity.cumsum()][sample.clip(min=0)]) > 0
    return ok & ~jumps & ~bad, bad


def windows(z, valid, metres, ratio):
    """Maximum number of disjoint qualifying intervals on the 2 Hz grid."""
    require(z.ndim == valid.ndim == 1 and len(z) == len(valid)+1 and
            valid.dtype == bool and 0 < metres and 0 <= ratio <= 1, 'Window input')
    dist = np.abs(np.diff(z))
    require(np.isfinite(dist[valid]).all(), 'Unobserved intervals')
    path = np.r_[0., np.where(valid, dist, 0.).cumsum()]
    out = []
    start = 0
    for end in range(1, len(z)):
        if not valid[end-1]:
            start = end
            continue
        if end-start < 2:
            continue
        i = np.arange(max(start, end-60), end-1)
        net = np.abs(z[end]-z[i])
        good = i[(net >= metres) & (net+1.e-10 >= ratio*(path[end]-path[i]))]
        if len(good):
            out.append((int(good[-1]), end))
            start = end
    return out


def previous(z, ok):
    rows = {}
    missed = np.r_[0, (~ok).cumsum()]
    for h in (10, 20, 30):
        for key, step in [('block', h), ('rolling', 1)]:
            i = np.arange(0, len(ok)-2*h+1, 2*step)
            i = i[missed[i] == missed[i+2*h]]
            rows[key+str(h)] = (len(i), int((np.abs(z[i+2*h]-z[i]) >= 5).sum()))
    rows['launch'] = (int(np.isfinite(z[1:]).sum()), int((np.abs(z[1:]-z[0]) >= 5).sum()))
    return rows


def summary(w):
    xy, ok, jumps = w.grid()
    clean, breaks = continuity(w, ok, jumps)
    z = xy[:, 0]+1j*xy[:, 1]
    first = launch(z, ok)
    z, ok, clean, jumps, breaks = (a[first:] for a in (z, ok, clean, jumps, breaks))
    prior = previous(z, ok)
    rolling = any(count for key, (_, count) in prior.items() if key.startswith('rolling'))
    any_block = any(count for key, (_, count) in prior.items() if key.startswith('block'))
    row = dict(records=1, valid=int(ok.sum()), gaps=int((ok & breaks).sum()),
               jump_flags=int((ok & jumps).sum()), clean=int(clean.sum()),
               block_record=int(any_block), rolling_record=int(rolling))
    for name, params in REGIMES.items():
        hits = windows(z, clean, *params)
        row[name] = len(hits)
        row[name+'_records'] = int(bool(hits))
        if name == 'straight5':
            row['shorter10'] = sum(j-i < 20 for i,j in hits)
            row['outside_block'] = int(bool(hits) and not any_block)
            row['outside_rolling'] = int(bool(hits) and not rolling)
            row['outside_launch'] = int(bool(hits) and not prior['launch'][1])
    row['before_screen'] = len(windows(z, ok, 5., .90))
    return row, prior


def verify(doc):
    require(doc['source'] == source(), 'Source changed')
    rows = doc['rows']
    require(set(rows) == {'all', *GROUPS, 'WU', 'OxIOD', 'Tyrex'}, 'Unexpected groups')
    for keys in (GROUPS, ('WU', 'OxIOD', 'Tyrex')):
        require(all(sum(rows[k][field] for k in keys) == value
                    for field, value in rows['all'].items()), 'Subtotal mismatch')
    require([rows[k]['records'] for k in ('WU','OxIOD','Tyrex')] == [26,15,2],
            'Prior cohort changed')
    for row in rows.values():
        require(all(type(n) is int and n >= 0 for n in row.values()) and
                row['straight5'] <= row['loose5'] <= row['any5'] and
                row['shorter10'] <= row['straight5'] <= min(row['straight3'],row['before_screen'])
                and row['clean'] <= row['valid'] <= row['clean']+row['gaps']+row['jump_flags'],
                'Invalid counts')
        for name in REGIMES:
            require(row[name+'_records'] <= min(row['records'],row[name]), 'Invalid record count')
        for name in ('outside_block','outside_rolling','outside_launch'):
            require(row[name] <= row['straight5_records'], 'Invalid missing records')
    old = json.loads(BASE.read_text('utf8'))['groups']
    for k in ('all', *GROUPS):
        require(set(doc['replay'][k]) == set(old), 'Unknown period')
        for h, values in doc['replay'][k].items():
            expected = old[h][k]
            require(values == [expected['all']['n'],expected['far']['n'],expected['far']['records']],
                    'Previous window totals changed')


def run():
    src = source()
    groups = defaultdict(Counter)
    replay = defaultdict(lambda: defaultdict(lambda: [0,0,0]))
    for w in walks():
        key = w.mode.split('_')[0]+('_run' if w.mode.endswith('_running') else '_walk')
        require(key in GROUPS, 'Unknown carry mode')
        row, prior = summary(w)
        for name in ('all', key, w.dataset):
            groups[name].update(row)
        for name in ('all', key):
            for h, (n, count) in prior.items():
                total = replay[name][h]
                total[0] += n
                total[1] += count
                total[2] += int(count > 0)
    doc = dict(source=src, rows=groups, replay=replay)
    verify(doc)
    return doc


if __name__ == '__main__':
    doc = run()
    if OUT.exists():
        require(json.loads(OUT.read_text('utf8')) == doc, 'Saved result changed')
    else:
        with OUT.open('x', encoding='utf8', newline='\n') as f:
            json.dump(doc, f, indent=2, allow_nan=False)
            f.write('\n')
    for key, row in doc['rows'].items():
        print(key, dict(row))
