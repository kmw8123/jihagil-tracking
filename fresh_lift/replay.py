"""Development-only pressure timestamp comparison. Sensor arrays stay in memory."""
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from carry_pressure.export import encode
from lift_causal import compare, clock, fusion, package, run as base
from lift_inertial import review, run, signals
from lift_inertial.signals import prior, prep, require

HERE = Path(__file__).resolve().parent
MODES = fusion.SCENARIOS
POLICIES = fusion.POLICIES
VARIANTS = ('reference', 'fresh')


def provenance():
    names = ('PLAN.md', 'replay.py', '../lift_causal/freeze.json', '../lift_causal/report.json',
             '../lift_causal/compare.mjs', '../lift_causal/compare.py',
             '../lift_causal/resources.json', '../lift_causal/portable.json')
    return {k: review.stamp(HERE / k) for k in names}


def gate(q, ticks, positive):
    """Only remove a confirmed vote. Preserve validity, timestamps and inertial policy."""
    require(len(q) == len(ticks) and np.all(np.diff(ticks) == .5) and
            np.isfinite(positive).all() and np.all(np.diff(positive) >= 0), 'Unordered clocks')
    out = q.copy()
    votes = np.flatnonzero(q[:, 2])
    if not len(votes):
        return out
    require(votes[0] > 0 and (q[votes, 1] == 1).all() and (q[votes-1, 1] == 1).all(),
            'Invalid confirmation pair')
    ix = np.searchsorted(positive, ticks, side='right') - 1
    for checks in [votes-1, votes]:
        require((ix[checks] >= 0).all() and
                (ticks[checks] - positive[ix[checks]] <= 1).all(), 'Unmatched vote')
    newer = positive[ix[votes]] > positive[ix[votes-1]]
    out[votes[~newer], 2] = 0
    return out


def sensors(archive, name):
    folder = name.rsplit('/', 1)[0]
    return [prep.read_sensor(archive, folder + '/' + k + '.txt', n)
            for k, n in [('Accelerometer', 4), ('Gyroscope', 4), ('Barometer', 2)]]


def times(series, q):
    first = min(v[0, 0] for v in series if len(v))
    last = max(v[-1, 0] for v in series if len(v))
    ticks = np.arange(int(np.ceil(2*first)), int(np.ceil(2*last))+1) * .5
    np.testing.assert_array_equal(ticks - first, q[:, 0])
    return ticks


def checked_gate(series, q):
    ticks = times(series, q)
    p = series[2]
    pos = p[p[:, 1] > 0, 0]
    out = gate(q, ticks, pos)
    m = len(ticks)//2
    cut = gate(q[:m], ticks[:m], pos[pos <= ticks[m-1]])
    np.testing.assert_array_equal(out[:m], cut)
    return out


def load():
    old = review.read(base.REPORT)
    base.verify(old)
    compare.verify(review.read(compare.REPORT))
    for name in ['aicos-lift-clock-v1.npz', 'aicos-lift-magnitude-v1-validation.npz']:
        require((prep.CACHE/name).is_file(), 'Build the existing lift_causal cache first')
    p, received, digest = clock.clocks()
    raw, source = signals.cache('validation')
    require(digest == old['seal']['clock'] and source == clock.HISTORY['seal']['validation']
            and len(raw) == len(p) == 943, 'Frozen inputs')
    events = []
    total = 0
    # Private pipe to the existing JS runtime. It uses the frozen model binaries.
    with compare.child(review.read(package.META)) as call:
        for q, t, x in zip(p, received, raw, strict=True):
            result = call(bin=encode(np.c_[t, x]), clock=encode(q))
            current = [(float(t[i]), int(i), int(d), float(score))
                       for i, d, score, alarm in result['pairs'] if alarm]
            total += len(current)
            events.append(current)
    require(total == review.read(compare.REPORT)['summaries']['alarms'], 'Inertial alarm count')
    return p, events


def observed(p):
    require(prep.sha(prep.ARCHIVE) == prep.OFFICIAL, 'AICOS source mismatch')
    count = Counter(records=len(p), ticks=sum(map(len, p)), approved=0, kept=0,
                    touched=0, changedRecords=0, gyroRecords=0)
    updated = []
    with ZipFile(prep.ARCHIVE) as z:
        names = signals.selected(z, signals.order('validation'))
        for name, q in zip(names, p, strict=True):
            n = int(np.count_nonzero(q[:, 2]))
            if not n:
                updated.append(q)
                continue
            series = sensors(z, name)
            new = checked_gate(series, q)
            k = int(np.count_nonzero(new[:, 2]))
            updated.append(new)
            count.update(approved=n, kept=k, touched=1, changedRecords=int(k != n),
                         gyroRecords=int(len(series[1]) > 0))
    require((count['touched'], count['approved']) == (59, 2045), 'Positive set changed')
    return updated, count


def evaluate(streams, events):
    outcomes = {k: {m: [] for m in MODES} for k in VARIANTS}
    checked = 0
    for q, alt, alarms in zip(*streams, events, strict=True):
        np.testing.assert_array_equal(q[:, :2], alt[:, :2])
        require(np.all((q[:, 2] == alt[:, 2]) | (alt[:, 2] == 0)), 'Added pressure vote')
        until = float(q[-1, 0])
        half = until / 2
        for policy, rows in zip(VARIANTS, [q, alt], strict=True):
            usable = rows[rows[:, 1] > 0]
            for mode in MODES:
                out = fusion.replay(usable, alarms, until, mode)
                partial = fusion.replay(usable[usable[:, 0] <= half],
                                        [e for e in alarms if e[0] <= half], half, mode)
                for k in POLICIES:
                    require(partial[k] == [e for e in out[k] if e[0] <= half], 'Future event')
                    if policy == 'fresh':
                        previous = outcomes['reference'][mode][-1][k]
                        require(not (Counter(out[k]) - Counter(previous)), 'New alarm')
                        if mode == 'missing':
                            require(previous == out[k], 'Changed inertial fallback')
                    checked += 1
                outcomes[policy][mode].append(out)
    require(checked == 16974, 'Clock coverage')
    return outcomes, dict(prefixChecks=checked, signatures={k: base.signature(v)
                                                         for k, v in outcomes.items()})


def main():
    pin = provenance()
    with threadpool_limits(limits=1):
        p, events = load()
        print('Loaded clocks and inertial predictions', len(events), flush=True)
        updated, stats = observed(p)
        print('Compared approved pressure timestamps', stats, flush=True)
        predictions, proof = evaluate((p, updated), events)
        require(proof['signatures']['reference'] == review.read(base.FROZEN)['signature']
                and pin == provenance(), 'Reference replay changed')
        lock = dict(source=pin, reference=True, support=stats, **proof)
        run.save(HERE/'lock.json', lock)
        from .score import report
        report(predictions, 'lock.json', 'report.json')


if __name__ == '__main__':
    main()
