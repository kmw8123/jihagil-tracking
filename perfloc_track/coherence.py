"""Measure whether a short directional check actually improves floor display."""
from collections import Counter
import json

import numpy as np
from threadpoolctl import threadpool_limits
from . import endpoints, learn, score, transfer as tr


def hold(floors, cue):
    """Accept a supported change now. Delay an unsupported proposal at most 3 s."""
    result = floors.copy()
    shown = pending = None
    wait = 0
    history = []
    for i, (f, v) in enumerate(zip(floors, cue, strict=True)):
        if not np.isfinite(f):
            shown = pending = None
            history.clear()
            continue
        history = (history + [v])[-12:]
        if shown is None or shown == f or v == -2:
            shown, pending = f, None
        else:
            if pending != f:
                wait, pending = 0, f
            if history.count(np.sign(f-shown)) >= 2 or wait >= 6:
                shown, pending = f, None
            else:
                wait += 1
        result[i] = shown
    return result


def version():
    return tr.version() | endpoints.setup()[0] | {
        'perfloc_track/coherence.py': learn.digest(score.HERE/'coherence.py')}


def run():
    _, weights = endpoints.setup()
    fixtures = tr.c.jsonfile(tr.c.HERE/'combined.json')['modes']
    files = tr.infer.frozen()
    pri = tr.c.p.ready()
    frames = {}
    stats = {k: Counter() for k in tr.MODES}
    for site, count in tr.rec.N.items():
        train = tr.c.p.train(site, pri)
        keys = tr.levels.h.channels(train)
        bank = tr.levels.h.join([tr.levels.h.marker(w, keys) for w in train])
        multi = len(np.unique(bank['floor'])) > 1
        for i in range(count):
            start, channels = tr.rec.record(site, i)
            signals, _ = tr.rec.sensors(channels, True, True)
            obs = tr.motion.encode(signals, start[0])
            floors, _ = tr.pressure_floors(start, obs, tr.rec.geo(site)[0])
            cue = endpoints.classify(obs, weights)['fallback']
            job = site, 'validation', i
            with np.load(tr.c.p.pm.cache(job, 'full'), allow_pickle=False) as f:
                weak = not bool(f['pressure'])
            w = tr.c.p.load(job, pri) if multi and weak else None
            if w is not None and ('POSI' in w or 'mark' in w):
                raise ValueError('Unexpected label in sensor stream')
            for mode in tr.MODES:
                a = tr.infer.get(site, i, mode, files)
                np.testing.assert_allclose(a['t'], obs['t'], rtol=0., atol=1.e-7)
                enabled = mode == 'research' and multi and weak
                view = tr.c.project(w, a, mode, keys, bank, enabled)
                pressure = tr.apply(view, floors)['both']
                confirmed = pressure.copy()
                confirmed[:, 2] = hold(pressure[:, 2], cue)
                n = len(cue)//2
                np.testing.assert_array_equal(hold(pressure[:n, 2], cue[:n]), confirmed[:n, 2])
                np.testing.assert_array_equal(confirmed[:, :2], view[:, :2])
                diff = np.isfinite(view[:, 2]) & (confirmed[:, 2] != view[:, 2])
                stats[mode].update(ticks=len(cue), affected=int(diff.sum()), walks=1,
                    affected_walks=int(diff.any()), no_barometer=int(weak))
                frames[site, i, mode] = (a['t'], view, pressure, confirmed, a['origin'], weak)
        print(site, flush=True)
    outcomes = {}
    for mode in tr.MODES:
        rows = []
        for site, count in tr.rec.N.items():
            for i in range(count):
                t, before, bar, after, origin, weak = frames[site, i, mode]
                y = tr.ev.truth(site, i)
                row = [tr.ev.evaluate(t, x, y, origin) for x in (before, bar, after)]
                rows.append((*row, np.full(len(y)-1, weak)))
        a, b, d = [np.vstack([r[i] for r in rows]) for i in range(3)]
        if tr.ev.tables(a) != fixtures[mode]['scores'] or tr.ev.tables(b) != tr.ev.tables(a):
            raise ValueError('Changed control')
        missing = np.concatenate([r[-1] for r in rows])
        out = {}
        for name, mask in [('all', np.ones(len(a), bool)), ('no_pressure', missing),
                           ('pressure', ~missing), ('change', a[:, 2] == 1)]:
            def rates(x):
                return np.column_stack([x[:, 1] == 1, tr.ev.success(x, 3.), tr.ev.success(x)])
            old, new = rates(a[mask]), rates(d[mask])
            out[name] = dict(n=len(old), before=old.sum(0).tolist(), after=new.sum(0).tolist(),
                             gains=(new & ~old).sum(0).tolist(), losses=(old & ~new).sum(0).tolist())
        outcomes[mode] = dict(counts=stats[mode], groups=out)
        print(mode, out['all'], out['no_pressure'], flush=True)
    if len(frames) != 126 or files != tr.infer.frozen():
        raise ValueError('Incomplete or altered forecasts')
    return outcomes


def main():
    src = version()
    outcomes = run()
    if src != version():
        raise ValueError('Stale inputs')
    (score.HERE/'coherence.json').write_text(json.dumps(dict(source=src, modes=outcomes),
        allow_nan=False, indent=2)+'\n', encoding='utf8', newline='\n')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
