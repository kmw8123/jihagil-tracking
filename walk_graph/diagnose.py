"""Post-hoc development diagnosis. No private rows, locations or times are exported."""
from collections import Counter, defaultdict

import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from tracking.train import xy
from . import evaluate as e, HERE, MODES, read, save, stamp, check

VIEWS = ('prior', 'support', 'raw_graph', 'graph')
REASONS = ('missing', 'wrong_floor', 'no_cell', 'raw_miss', 'raw_hit')


def version():
    names = ('diagnose.py __init__.py evaluate.py predict.py learn.py filter.py fit.json '
             '../moving_grid/decision.py ../moving_grid/after.py ../tracking/train.py '
             '../tracking/evaluate.py ../recorder_channels/evaluate.py ../route_transfer/evaluate.py')
    return stamp(names+' '+' '.join(f'{prefix}-{m}.json'
                                    for m in MODES for prefix in ('results', 'stream')))


def nearby(points, floor, positions):
    """Nearest training cell centre at the actual level. Evaluation only."""
    if (points.ndim != 2 or points.shape[1] != 3 or positions.shape != (len(floor), 2)
            or floor.ndim != 1 or not all(np.isfinite(x).all() for x in (points, floor, positions))):
        raise ValueError('Invalid survey or references')
    within = np.zeros(len(floor), bool)
    for f in np.unique(floor):
        cells = points[points[:, 0] == f, 1:]
        rows = floor == f
        if len(cells):
            within[rows] = cKDTree(cells).query(positions[rows])[0] <= 5.
    return within


def classify(scores, covered):
    """Return mutually exclusive conditions plus paired 5 m outcome masks."""
    base = scores['prior']
    same = base[:, 1] == 1
    known = np.isfinite(base[:, 0])
    if covered.shape != known.shape or covered.dtype != bool or (same & ~known).any():
        raise ValueError('Malformed coverage')
    masks = {}
    for k in VIEWS:
        score = scores[k]
        if (score.shape != base.shape or not np.array_equal(score[:, 1:], base[:, 1:])
                or not np.array_equal(np.isfinite(score[:, 0]), known)):
            raise ValueError('Unpaired outcomes')
        masks[k] = e.ev.success(score)
        masks[k+'_3m'] = e.ev.success(score, 3.)
    raw, screen = masks['raw_graph'], masks['graph']
    groups = dict(missing=~known, wrong_floor=known & ~same, no_cell=same & ~covered,
                  raw_miss=same & covered & ~raw, raw_hit=same & covered & raw)
    masks.update(n=np.ones_like(same), covered=covered, floor=same, graph_failure=~screen)
    for k in VIEWS[:-1]:
        masks[k+'_gain'] = ~masks[k] & screen
        masks[k+'_loss'] = masks[k] & ~screen
    return groups, masks


def tally(scores, covered, subsets, result):
    groups, masks = classify(scores, covered)
    for key, subset in subsets.items():
        for name, group in dict(all=masks['n'], **groups).items():
            selected = subset & group
            result[key][name].update({k: int(np.count_nonzero(selected & v)) for k, v in masks.items()})


def validate(report, ref, mode):
    expected = (9, 607) if mode == 'external' else (63, 691)
    check((report['walks'], report['groups']['all']['all']['n']) == expected, 'Coverage')
    check(report['walks'] == ref['walks'] and mode == ref['mode'], 'Wrong reference')
    for subset, groups in report['groups'].items():
        total = groups['all']
        check(set(groups) == {'all', *REASONS}, 'Missing condition')
        for k, n in total.items():
            check(sum(groups[g][k] for g in REASONS) == n, 'Condition count')
        for name, row in groups.items():
            n = row['n']
            check(all(type(x) is int and 0 <= x <= n for x in row.values()), 'Invalid total')
            check(row['graph']+row['graph_failure'] == n, 'Invalid misses')
            if name in ('missing', 'wrong_floor'):
                check(not row['floor'], 'Incorrect floor assignment')
            if name in ('no_cell', 'raw_miss', 'raw_hit'):
                check(row['floor'] == n and row['covered'] == (0 if name == 'no_cell' else n),
                      'Incorrect cell assignment')
            if name in ('raw_miss', 'raw_hit'):
                check(row['raw_graph'] == (n if name == 'raw_hit' else 0), 'Raw bucket')
            for k in VIEWS:
                check(row[k+'_3m'] <= row[k] <= row['floor'], 'Radii or floor')
                if k != 'graph':
                    gain, loss = row[k+'_gain'], row[k+'_loss']
                    check(row[k]+gain-loss == row['graph'] and gain <= n-row[k] and loss <= row[k],
                          'Incorrect difference')
        for k in VIEWS:
            reference = ref['values'][k]
            if subset == 'all':
                r = reference['scores']
                want = (r['references'], r['floor_count'], r['pass3'], r['pass5'])
                check(groups['missing']['n'] == r['missing'], 'Missing references')
            else:
                r = reference['subsets'][subset]
                want = (r['n'], r['floor'], r['near'], r['hit'])
            check((total['n'], total['floor'], total[k+'_3m'], total[k]) == want, 'Score mismatch')
    groups = report['groups']
    for subset in (('single', 'multi'), e.p.sites(mode)):
        for condition, row in groups['all'].items():
            for k, n in row.items():
                check(sum(groups[g][condition][k] for g in subset) == n, 'Subset mismatch')
    for k in VIEWS[:-1]:
        paired = (ref['values']['graph']['paired'] if k == 'prior' else ref['paired'][k+'-graph'])['5']
        for tag in ('gain', 'loss'):
            check(groups['all']['all'][k+'_'+tag] == paired[tag], 'Changed pairings')


def run(mode):
    ref = read('results-'+mode)
    check(ref['source'] == e.version(mode), 'Changed experiment')
    files = e.p.ready(mode)
    result = defaultdict(lambda: defaultdict(Counter))
    cells = {s: e.p.learn.load(s)['points'] for s in e.p.sites(mode)}
    visited = set()
    for site, i, data in e.after.walks(mode):
        check((site, i) not in visited, 'Repeated walk')
        visited.add((site, i))
        a = e.p.load(mode, site, i, files)
        for key in ('t', 'base', 'v', 'origin'):
            np.testing.assert_array_equal(a[key], data[key])
        views = dict(prior=a['base'], graph=a['graph'], raw_graph=a['raw_graph'],
                     support=e.decision.screen(data, e.decision.deterministic(data['x'])))
        # Open the reference only once all four estimates are frozen.
        truth = e.ev.truth(site, i)
        scores = {k: e.ev.evaluate(a['t'], v, truth, a['origin']) for k, v in views.items()}
        covered = nearby(cells[site], truth[1:, 3], xy(truth[1:], a['origin']))
        change = np.diff(truth[:, 3]) != 0
        all_rows = np.ones_like(change)
        subsets = {'all': all_rows, 'change': change, site: all_rows,
                   'multi': all_rows & change.any(), 'single': all_rows & ~change.any()}
        tally(scores, covered, subsets, result)
    check(files == e.p.ready(mode) and ref['source'] == e.version(mode), 'Changed stream')
    report = dict(walks=len(visited), groups=result)
    validate(report, ref, mode)
    print(mode, {k: v['graph_failure'] for k, v in result['all'].items()}, flush=True)
    return report


def main():
    src = version()
    modes = {m: run(m) for m in MODES}
    check(src == version(), 'Changed source')
    doc = dict(source=src, modes=modes)
    if (HERE/'diagnosis.json').exists():
        check(doc == read('diagnosis'), 'Changed diagnosis')
    else:
        save('diagnosis', doc)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
