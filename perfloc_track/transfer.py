"""Compare pressure corrections against the same locked IPIN development displays."""
from collections import Counter
import hashlib
import json
import numpy as np
from threadpoolctl import threadpool_limits
from recovery.guard import guarded
from recorder_channels import replay as rec
from route_transfer import combined as c, infer, levels, evaluate as ev
from tracking import motion
from . import raw, score, turns

MODES = ('phone', 'research')
KEYS = ('base', 'fast', 'slow', 'quiet', 'both')


def version():
    more = ('perfloc_track/transfer.py', 'recovery/guard.py', 'route_transfer/combined.json',
            'route_transfer/combined.py', 'recorder_channels/replay.py')
    return score.version() | {k: hashlib.sha256((raw.ROOT/k).read_bytes().replace(
        b'\r\n', b'\n')).hexdigest() for k in more}


def pressure_floors(start, obs, geo):
    """Keep the same start and floor map. Swap the barometric measurement only."""
    p = obs['p']
    if not np.isfinite(p[0]):
        return None, ([], [])
    z = -8434.5*np.log(p[1:]/p[0])
    values, fits = turns.variants(z, obs['turn'], obs['valid'])
    result = {}
    for key, value in values.items():
        u = p.copy()
        mask = np.isfinite(z) & (z != value)
        u[1:][mask] = p[0]*np.exp(-value[mask]/8434.5)
        result[key] = guarded(dict(p=u), geo, start[3])[:, 1]
    return result, fits


def apply(view, variants):
    # Existing radio/other overrides of the pressure result remain in force.
    out = {k: view.copy() for k in KEYS}
    if variants is not None:
        eligible = view[:, 2] == variants['base']
        for k in KEYS:
            out[k][eligible, 2] = variants[k][eligible]
    return out


def evaluate():
    fixtures = c.jsonfile(c.HERE/'combined.json')['modes']
    files = infer.frozen()
    pri = c.p.ready()
    frames = {}
    stats = Counter()
    changed = {m: Counter() for m in MODES}
    for site, count in rec.N.items():
        train = c.p.train(site, pri)
        keys = levels.h.channels(train)
        bank = levels.h.join([levels.h.marker(w, keys) for w in train])
        multi = len(np.unique(bank['floor'])) > 1
        for i in range(count):
            start, channels = rec.record(site, i)
            signals, _ = rec.sensors(channels, True, True)
            obs = motion.encode(signals, start[0])
            variants, fits = pressure_floors(start, obs, rec.geo(site)[0])
            job = site, 'validation', i
            with np.load(c.p.pm.cache(job, 'full'), allow_pickle=False) as f:
                weak = not bool(f['pressure'])
            w = c.p.load(job, pri) if multi and weak else None
            if w is not None and ('POSI' in w or 'mark' in w):
                raise ValueError('Truth in sensor stream')
            stats.update(walks=1, ticks=len(obs['t']), barometer=int(variants is not None),
                         switchback_walks=int(bool(fits[0])), fits=len(fits[0]),
                         adjusted_walks=int(bool(fits[1])), fits_quiet=len(fits[1]))
            for mode in MODES:
                a = infer.get(site, i, mode, files)
                np.testing.assert_allclose(a['t'], obs['t'], rtol=0., atol=1.e-7)
                enabled = mode == 'research' and multi and weak
                view = c.project(w, a, mode, keys, bank, enabled)
                displays = apply(view, variants)
                for k, display in displays.items():
                    np.testing.assert_array_equal(display[:, :2], view[:, :2])
                    mask = np.isfinite(view[:, 2]) & (view[:, 2] != display[:, 2])
                    changed[mode].update({k: int(mask.sum()), k+'_walks': int(mask.any())})
                frames[site, i, mode] = (a['t'], displays, a['origin'])
        print('Predicted', site, count, flush=True)
    result = {}
    for mode in MODES:
        rows = {k: [] for k in KEYS}
        for site, count in rec.N.items():
            for i in range(count):
                t, displays, origin = frames[site, i, mode]
                y = ev.truth(site, i)
                for k in KEYS:
                    rows[k].append(ev.evaluate(t, displays[k], y, origin))
        rows = {k: np.vstack(v) for k, v in rows.items()}
        reports = {k: ev.tables(v) for k, v in rows.items()}
        if reports['base'] != fixtures[mode]['scores']:
            raise ValueError('Control metrics changed')
        paired = {}
        for k, candidate in rows.items():
            hits = {}
            for label, dist in [('floor', None), ('joint3', 3.), ('joint5', 5.)]:
                def passed(z):
                    return z[:, 1].astype(bool) if dist is None else ev.success(z, dist)
                old, new = passed(rows['base']), passed(candidate)
                hits[label] = dict(gain=int((new & ~old).sum()), loss=int((old & ~new).sum()))
            paired[k] = hits
        print(mode, dict(changed[mode]), {k: (v['floor_count'], v['pass3'], v['pass5'])
                                         for k, v in reports.items()}, flush=True)
        result[mode] = dict(changed=changed[mode], scores=reports, paired=paired)
    if len(frames) != 126 or files != infer.frozen():
        raise ValueError('Incomplete or changed development set')
    return dict(counts=stats, modes=result)


def main():
    src = version()
    data = evaluate()
    if src != version():
        raise ValueError('Implementation changed')
    print(data['counts'], flush=True)
    (score.HERE/'transfer.json').write_text(json.dumps(dict(source=src, **data),
        allow_nan=False, indent=2)+'\n', encoding='utf8', newline='\n')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
