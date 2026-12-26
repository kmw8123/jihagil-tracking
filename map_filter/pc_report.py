"""Read only approved counts and file fingerprints from a separately audited PC run."""
from pathlib import Path
from .evaluate import HERE, read, require, save, stamp

MODES = ('vector', 'optical', 'joint', 'plus', 'minus')
CONDITIONS = ('hand', 'pocket', 'hand-fast', 'pocket-fast',
              'hand-normal', 'pocket-normal', 'hand-slow', 'pocket-slow')
COUNTS = ('n', 'menus', 'missing', 'wrongDeck', 'far', 'hit3', 'hit5', 'loss', 'recovered', 'last', 'fast')


def extract(row):
    r = {k: row[k] for k in COUNTS}
    require(all(type(n) is int and n >= 0 for n in r.values()), 'Counts only')
    require(r['n'] == sum(r[k] for k in ('hit5', 'missing', 'wrongDeck', 'far')), 'Partition')
    require(r['hit3'] <= r['hit5'] and r['last'] <= r['menus'], 'Bounds')
    return r


def run(folder):
    q = read(folder / 'experiment.json')
    require(q['synthetic'] and not q['fieldVerified'] and q['seed'] == 20261226, 'Scope')
    require((q['stations'], q['menus'], q['finished'], q['traceUsed']) == (102, 204, 30, 61619), 'Coverage')
    require(q['digest'] == read(HERE / 'freeze.json')['model'], 'Different estimator')
    files = {}
    for name in ('adapter.mjs', 'PLAN.md', 'experiment.mjs', 'CONTRACT.md', 'benchmark.mjs', 'run.py',
                 '../../../../../jihagil-tracking/map_filter/particles.mjs'):
        require(stamp(folder / name) == q['frozen'][name], 'PC code changed')
        files[Path(name).name] = stamp(folder / name)
    require(files['particles.mjs'] == stamp(HERE / 'particles.mjs'), 'Different filter')
    out = dict(synthetic=True, fieldVerified=False, seed=20261226, stations=102, menus=204, finished=30,
               developmentPeople=2, developmentWalks=26, traceUsed=61619,
               source=stamp(folder / 'experiment.json'), files=files, model=q['digest'])
    for key, arm in [('baseline', 'groups'), ('candidate', 'candidate')]:
        out[key] = {m: extract(q[arm]['all'][m]) for m in MODES}
        out[key]['jointGroups'] = {g: extract(q[arm][g]['joint']) for g in CONDITIONS}
    for k in MODES:
        require(all(q['audit'][k][x] == 0 for x in ('displayOver750', 'displayOver875', 'inputOver750')),
                'Limit exceeded')
    out['stationPairs'] = {k: int(q['stationsJoint'][k]) for k in ('better', 'tied', 'worse')}
    require(sum(out['stationPairs'].values()) == 102, 'Station count')
    out['accept'] = bool(q['accept'])
    save(HERE / 'pc.json', out)


def conflict(folder):
    q = read(folder / 'result.json')
    prior = read(HERE / 'pc.json')
    require(q['synthetic'] and not q['fieldVerified'] and q['seed'] == 20261226, 'Scope')
    require((q['stations'], q['menus'], q['finished'], q['traceUsed']) == (102, 204, 30, 61619), 'Coverage')
    require(q['digest'] == prior['model'], 'Different estimator')
    require(q['frozen']['../particle-surface/experiment.json'] == prior['source'], 'Different replay')
    files = {}
    for name in ('adapter.mjs', 'PLAN.md', 'experiment.mjs', 'policy.mjs', 'benchmark.mjs', 'run.py'):
        require(stamp(folder / name) == q['frozen'][name], 'Code drift')
        files[name] = stamp(folder / name)
    out = dict(synthetic=True, fieldVerified=False, postHoc=True, seed=20261226,
               source=stamp(folder / 'result.json'), files=files, previous=stamp(HERE / 'pc.json'))
    for key, arm in [('baseline', 'groups'), ('candidate', 'previous')]:
        for mode in MODES:
            require(prior[key][mode] == extract(q[arm]['all'][mode]), 'Paired input')
        for group in CONDITIONS:
            require(prior[key]['jointGroups'][group] == extract(q[arm][group]['joint']), 'Condition')
    out['candidate'] = {m: extract(q['candidate']['all'][m]) for m in MODES}
    out['candidate']['jointGroups'] = {g: extract(q['candidate'][g]['joint']) for g in CONDITIONS}
    out['stationPairs'] = {k: int(q['stationsJoint'][k]) for k in ('better', 'tied', 'worse')}
    require(sum(out['stationPairs'].values()) == 102, 'Station count')
    keys = ('menus', 'n', 'baseline5', 'new_open', 'old_changed', 'new_changed', 'old_worse', 'new_worse',
            'old_hit5', 'new_hit5', 'new_changeBeforeFirst', 'new_changeWhileClosed', 'new_over750',
            'new_over875', 'new_stopChanged')
    out['interventions'] = {
        group: {m: {k: int(q['audit'][group][m][k]) for k in keys}
                for m in MODES if m in q['audit'][group]}
        for group in ('all', 'good95', 'perfect')}
    out['accept'] = bool(q['accept'])
    save(HERE / 'conflict.json', out)


if __name__ == '__main__':
    import sys
    run(Path(sys.argv[1]))
    if len(sys.argv) == 3:
        conflict(Path(sys.argv[2]))
