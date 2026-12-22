"""After scoring, summarize movements across a fixed distance threshold.

This module only describes the completed comparison, never rescoring another
model. It exports no timestamps, positions, network IDs or individual tracks.
"""
import json
import numpy as np
from .. import guard, layout, grade


def intervals(mask, old, new, old_base, new_base, shift, floors, gap):
    def span(v):
        x = v[mask]
        if not len(x):
            return None
        return [round(float(x.min()), 3), round(float(x.max()), 3)]
    return dict(count=int(mask.sum()),
                runs=int(np.count_nonzero(mask & ~np.r_[False, mask[:-1]])),
                below=int(np.count_nonzero(mask & (floors < 0))),
                gap30=int(np.count_nonzero(mask & gap)),
                off_m=span(old), on_m=span(new), display_shift_m=span(shift),
                before_off_m=span(old_base), before_on_m=span(new_base),
                already_worse_before=int(np.count_nonzero(mask & (old_base < new_base))))


def main():
    report = json.loads((guard.HERE/'scores.json').read_text('utf8'))
    root = guard.verify()
    sealed = root/'sealed.json'
    if guard.fingerprint(sealed) != report['sealed_sha256']:
        raise ValueError('Results differ')
    ids = json.loads(sealed.read_text('utf8'))['forecasts']
    release = layout.ipin2018
    with release.archive() as z, z.open(release.GT_PATH) as f:
        y = np.stack(list(layout.markers(f)))[1:]
    t = y[:,0]
    points = {}
    for arm in ('no_seoul', 'research'):
        name = '2018-01-'+arm
        path = root/(name+'.npz')
        if guard.fingerprint(path) != ids[name]['sha256']:
            raise ValueError('Changed predictions')
        with np.load(path, allow_pickle=False) as a:
            ix = np.searchsorted(a['t'], t, side='right')-1
            if (ix < 0).any() or (t - a['t'][ix] > .501).any():
                raise ValueError('Comparison requires paired valid fixes')
            gap = grade._gap(t, a['gnss'])
            xy = grade._xy(y, a['origin'])
            for key in ('base', 'view'):
                shown = a[key][ix]
                if not np.array_equal(shown[:,2], y[:,3]) or not np.isfinite(shown).all():
                    raise ValueError('Only valid for this all-floors-correct comparison')
                points[arm, key] = shown[:,:2]-xy
    errors = {k: np.linalg.norm(v, axis=1) for k,v in points.items()}
    off, on = (errors[k,'view'] for k in ('no_seoul','research'))
    shift = np.linalg.norm(points['no_seoul','view'] - points['research','view'], axis=1)
    results = {}
    for radius in (3, 5):
        paired = report['results']['seoul_effect']['paired'][str(radius)]
        for key, mask in [('gain', (off > radius) & (on <= radius)),
                          ('loss', (off <= radius) & (on > radius))]:
            if mask.sum() != paired[key]:
                raise ValueError('Pairing mismatch')
            results[f'{key}_{radius}'] = intervals(mask, off, on, errors['no_seoul','base'],
                                                   errors['research','base'], shift, y[:,3], gap)
    guard.write(guard.HERE/'effects.json', dict(scores=guard.fingerprint(guard.HERE/'scores.json'),
                                               changed=results))


if __name__ == '__main__':
    main()
