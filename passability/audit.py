"""Retrospective aggregate audit on the existing 63 IPIN development walks."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import numpy as np
from threadpoolctl import threadpool_limits
from moving_grid import evaluate as e, read, check, digest, SITES
from tracking.train import xy
from wall_field import atlas
from . import load, segments, STEP, MARGIN

HERE = Path(__file__).resolve().parent
FILE = HERE / 'aggregate.json'
VIEWS = ('prior', 'support', 'raw')
MODES = ('phone', 'research')


def version():
    files = ('__init__.py audit.py ../wall_field/atlas.py ../moving_grid/decision.py '
             '../moving_grid/evaluate.py ../moving_grid/generate.py ../moving_grid/results-phone.json '
             '../moving_grid/results-research.json ../route_transfer/evaluate.py ../tracking/train.py '
             '../tracking/evaluate.py ../paired/score.py')
    return {name: digest(HERE / name) for name in files.split()}


def count(**masks):
    return Counter({k: int(np.count_nonzero(v)) for k, v in masks.items()})


def inspect(layers, view):
    """Only the two adjacent displayed positions enter a segment query."""
    z = view[:, 0]+1j*view[:, 1]
    f = view[:, 2]
    finite = np.isfinite(view).all(1)
    good = finite[1:] & finite[:-1]
    same = good & (f[1:] == f[:-1])
    known = same & np.isin(f[1:], list(layers))
    q = segments(layers, np.where(same, f[1:], np.nan), z[:-1], z[1:])
    valid = q['valid']
    flag = q['outside'] > 0
    distance = abs(np.diff(z))
    tick = count(missing=~good, change=good & ~same, uncharted=same & ~known,
                 bounds=known & ~valid, valid=valid, flagged=flag, end_out=q['end_m'] > MARGIN,
                 over_2m=q['max_m'] > 2., stationary=valid & (distance < .01),
                 moving=valid & (distance >= .01), moving_flagged=flag & (distance >= .01),
                 jumps=valid & (distance > 1.50001))
    tick.update(walks=1, ticks=len(f), intervals=len(same),
                fraction_sum=float(np.nansum(q['outside'])))
    check(tick['valid']+tick['bounds']+tick['uncharted']+tick['change']+tick['missing']
          == tick['intervals'], 'Intervals do not partition')
    # First tick has no preceding output. The longer window is strictly retrospective.
    valid = np.r_[False, valid]
    flag = np.r_[False, flag]
    def recent(mask):
        c = np.r_[0, mask.cumsum()]
        n = np.arange(1, len(c))
        return c[n]-c[(n-8).clip(0)]
    return tick, (valid, flag, recent(valid) == 8, recent(flag) > 0)


def grades(score, k, state):
    hit = e.ev.success(score)
    floor = score[:, 1].astype(bool)
    out = count(hit=hit, floor=floor, hit3=e.ev.success(score, 3.))
    out.update(n=len(hit))
    for name, valid, flag in (('last', *state[:2]), ('past4', *state[2:])):
        for label, m in (('unknown', ~valid), ('flagged', valid & flag), ('clear', valid & ~flag)):
            keep = m[k]
            group = count(n=keep, hit=keep & hit, wrong_floor=keep & ~floor,
                          wrong_xy=keep & floor & ~hit)
            out.update({name+'_'+label+'_'+tag: val for tag, val in group.items()})
    return out


def reference(layers, y, origin):
    a = xy(y[1:], origin)
    z = a[:, 0]+1j*a[:, 1]
    f = y[1:, 3]
    q = segments(layers, f, z, z)
    out = count(mapped=np.isin(f, list(layers)), valid=q['valid'],
                outside=q['end_m'] > MARGIN, over_2m=q['end_m'] > 2.)
    out.update(n=len(z))
    return out


def summarize(counter):
    out = dict(counter)
    if 'fraction_sum' in out:
        total = out.pop('fraction_sum')
        out['mean_outside'] = round(total/out['valid'], 8) if out['valid'] else None
    return out


def run(mode):
    lock = read('results-'+mode)
    check(lock['source'] == e.version(mode), 'Different moving-grid sources')
    prepared = e.g.ready(mode, 'validation')
    files = e.cache.ready(mode)
    ctrl = atlas.c.load('control')
    check(ctrl['source'] == atlas.c.source(), 'Different map control')
    stats = defaultdict(lambda: defaultdict(Counter))
    for site in SITES:
        layers = load(site)
        map_origin = atlas.c.inputs((site, 'train', 0), ctrl['files'])['origin'] if layers else None
        for i in range(e.g.c.infer.rec.N[site]):
            a = e.g.load('validation-'+mode, site, i, prepared)
            frozen = e.cache.load(site, i, mode, files)
            if layers:
                np.testing.assert_allclose(frozen['origin'], map_origin, atol=1.e-10, rtol=0.)
            for tag in ('base', 'v', 't'):
                np.testing.assert_array_equal(frozen[tag], a[tag])
            raw = a['base'].copy()
            raw[:, 0], raw[:, 1] = a['z'].real, a['z'].imag
            support = e.d.screen(a, e.d.deterministic(a['x']))
            views = dict(prior=a['base'], support=support, raw=raw)
            inspections = {key: inspect(layers, val) for key, val in views.items()}
            # Truth opens only after all display and drawing decisions for this walk.
            y = e.ev.truth(site, i)
            k = a['t'].searchsorted(y[1:, 0], side='right')-1
            check(len(k) and k.min() >= 0 and (y[1:, 0]-a['t'][k] <= .501).all(), 'Bad clock')
            truth = reference(layers, y, frozen['origin'])
            for group in ('all', site):
                stats[group]['reference'].update(truth)
            for key in VIEWS:
                ticks, state = inspections[key]
                score = e.ev.evaluate(a['t'], views[key], y, frozen['origin'])
                row = grades(score, k, state)
                for group in ('all', site):
                    stats[group][key+'_time'].update(ticks)
                    stats[group][key+'_marks'].update(row)
        print(mode, site, stats[site]['reference']['valid'], flush=True)
    for key in VIEWS:
        t, m = (stats['all'][key+'_'+tag] for tag in ('time', 'marks'))
        ref = lock['values'][key]['scores']
        check((t['walks'], t['ticks'], t['intervals'], m['n']) == (63, 56533, 56470, 691)
              and (m['hit'], m['hit3'], m['floor']) ==
              (ref['pass5'], ref['pass3'], ref['floor_count']), 'Baseline mismatch')
        if key != 'raw':
            check(not t['jumps'], 'Unexpected screen movement')
    check(prepared == e.g.ready(mode, 'validation') and files == e.cache.ready(mode),
          'Inputs changed')
    return {name: {key: summarize(row) for key, row in items.items()}
            for name, items in stats.items()}


def main():
    src = version()
    meta = atlas.c.load('atlas')
    floors = {site: {f: record['grid_m'] for f, record in meta['survey'].get(site, {}).get('4', {}).items()}
              for site in SITES}
    modes = {mode: run(mode) for mode in MODES}
    for group in (*SITES, 'all'):
        check(modes['phone'][group]['reference'] == modes['research'][group]['reference'],
              'Different reference cohort')
    check(src == version() and meta == atlas.c.load('atlas'), 'Source or atlas changed')
    result = dict(source=src, grid_m=floors, step_m=STEP, margin_m=MARGIN, modes=modes)
    if FILE.exists():
        check(result == json.loads(FILE.read_text('utf8')), 'Previous audit differs')
    else:
        with FILE.open('x', encoding='utf8', newline='\n') as out:
            json.dump(result, out, indent=2, allow_nan=False)
            out.write('\n')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
