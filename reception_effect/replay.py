"""Full-reception replay on the five registered IPIN development buildings only."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json

import numpy as np
from threadpoolctl import threadpool_limits
from pressure_pair import policy, read, check, SITES
from . import effect

e, j = policy.e, policy.j
r = j.r
HERE = Path(__file__).resolve().parent
OUTPUT = HERE/'results.json'


def version():
    names = ('__init__.py PLAN.md effect.py replay.py ../pressure_pair/policy.py '
             '../pressure_pair/policy.json ../pressure_pair/joint-original.json '
             '../pressure_pair/joint.py ../pressure_pair/evaluate.py ../pressure_pair/posterior.py '
             '../walk_graph/predict.py ../walk_graph/live.py ../walk_graph/live_check.py '
             '../walk_graph/radio.py ../walk_graph/filter.py ../walk_graph/learn.py '
             '../moving_grid/generate.py ../moving_grid/field.py ../moving_grid/receiver.py '
             '../moving_grid/recover.py ../signal_sequence/history.py ../motion_radius/learn.py '
             '../route_transfer/evaluate.py ../recorder_channels/evaluate.py '
             '../tracking/evaluate.py ../paired/score.py')
    return {k: hashlib.sha256((HERE/k).read_bytes()).hexdigest() for k in names.split()}


def manifests():
    return dict(prior=e.d.prior.ready('phone'), active=j.g.r.ready(), seed=policy.post.ready(),
                controls=j.ready('original'), prepared=r.g.p.ready())


def inputs(site, i, files):
    old = e.d.prior.load('phone', site, i, files['prior'])
    raw = j.g.r.load(site, i, files['active'])
    np.testing.assert_array_equal(old['t'], raw['t'])
    launch = old['t'][0]-.5
    with np.load(j.g.rec.source(site, i), allow_pickle=False) as f:
        p = f['PRES']
    active = policy.available(launch, p)
    check(active == bool(raw['present']), 'Unexpected change of launch branch')
    if active:
        a = {k: old[k] for k in ('t', 'v', 'base')}
    else:
        seed = policy.post.load(site, i, files['seed'])
        a = dict(t=raw['t'], base=seed, v=raw['v'])
    job = (site, 'validation', i)
    w = r.g.p.load(job, files['prepared'])
    check(not {'mark', 'f', 'POSI', 'z'} & set(w), 'Labeled input')
    return active, a, old['origin'], w, job


def compare(site, i, files, materials):
    net, keys, atlas, grid, graph = materials
    active, a, origin, w, job = inputs(site, i, files)
    obs = j.live.inputs('full', w, job, keys, hashlib.sha256())
    p, received = r.predict.score_stream(obs, a, net, 'research', keys)
    code = effect.analyze(obs, keys)
    np.testing.assert_array_equal(received, code[-1] > 0)
    revised = code[-1] == 4
    n = len(received)//2
    early = r.g.c.infer.truncate(obs, n)
    np.testing.assert_array_equal(code[:, :n], effect.analyze(early, keys))
    # The launch policy uses the original frozen display only on the pressure branch.
    if active:
        baseline = j.load('original', site, i, files['controls'])['fusion']
    else:
        baseline = j.apply(a, p, received, atlas, grid, graph)['fusion']
    switched = not np.array_equal(received, revised)
    screen = (j.apply(a, p, revised, atlas, grid, graph)['fusion']
              if switched else baseline.copy())
    if i == 0:
        left = {k: v[:n] for k, v in a.items()}
        for flag, target in ((received, baseline), (revised, screen)):
            early_view = j.apply(left, p[:n], flag[:n], atlas, grid, graph)['fusion']
            np.testing.assert_allclose(target[:n], early_view, rtol=0., atol=1.e-7)
    for path in (baseline, screen):
        np.testing.assert_array_equal(path[:, 2], a['base'][:, 2])
        check(np.isfinite(path).all(), 'Missing path')
    controls = e.counts(baseline)
    controls.update(barometer=int(active))
    signals = Counter(ticks=len(p), walks=1, times=len(np.unique(obs['time'])),
                      ticks_with_reception=int(received.sum()), wifi=int((obs['kind'] == 0).sum()),
                      ble=int((obs['kind'] == 1).sum()))
    delta = np.linalg.norm(baseline[:, :2]-screen[:, :2], axis=1)
    rates = effect.counts(code)
    rates.update(ticks=len(p), walks=1, flag_changed=int((received != revised).sum()),
                 walks_changed=int(switched), screen_changed=int((delta > 1.e-6).sum()),
                 over_1m=int((delta > 1.).sum()), over_5m=int((delta > 5.).sum()),
                 screen_prefix=int(i == 0))
    # Existing paired score functions expect the first method to be called "masked".
    # Here it is the published pressure policy, with no additional masking.
    paths = dict(masked=baseline, effective=screen)
    motion = {k: e.ev.motion(a['base'], path) for k, path in paths.items()}
    row = e.row(site, i, a['t'], origin, active, paths)
    return row, controls, signals, rates, motion


def summarize(rows):
    group = e.group(rows)
    group['scores']['policy'] = group['scores'].pop('masked')
    for key in ('policy', 'effective'):
        prediction = group['scores'][key]
        check(prediction['missing'] == 0 and prediction['pass3'] <= prediction['pass5']
              <= prediction['floor_count'], 'Malformed score')
    return group


def validate(result, ref):
    by = result['groups']
    overall = by['all']
    before = overall['scores']['policy']
    after = overall['scores']['effective']
    check((overall['walks'], overall['routes'], before['references'], before['pass3'],
           before['pass5'], before['floor_count'], before['level_changes'], before['changes_joint'])
          == (63, 25, 691, 496, 583, 675, 98, 62), 'Previous score changed')
    check(before['floor_count'] == after['floor_count'] and result['counts'] == ref['counts'],
          'Changed launch policy')
    for tag, key in (('all', 'all'), ('with_pressure', 'removed'), ('without_pressure', 'absent')):
        check(by[tag]['scores']['policy'] == ref['groups'][key]['scores']['policy'], 'Stale baseline')
    check(result['samples'] == read('joint-original')['samples'], 'Receiver changed')
    for name, row in by.items():
        old, new = (row['scores'][k] for k in ('policy', 'effective'))
        for tag in ('references', 'level_changes', 'floor_count', 'change_floor'):
            check(old[tag] == new[tag], 'Floor assignment changed')
        for radius in ('3', '5'):
            delta = row['paired']['effective'][radius]
            check(old['pass'+radius]+delta['gain']-delta['loss'] == new['pass'+radius],
                  'Inconsistent gains')
        rates = result['reception'][name]
        for ch in effect.CHANNELS:
            check(sum(rates[ch+'_'+k] for k in effect.NAMES) == rates['ticks'], 'Incomplete classes')
        check(rates['walks'] == row['walks'] and rates['flag_changed'] ==
              rates['ticks']-rates['combined_changed']-rates['combined_no_reception'],
              'Missing updates')
    for subset in (SITES, ('with_pressure', 'without_pressure')):
        for key, count in result['reception']['all'].items():
            check(sum(result['reception'][s][key] for s in subset) == count, 'Different frame counts')
        for label in ('policy', 'effective'):
            for key in ('references', 'pass3', 'pass5', 'changes_joint'):
                check(sum(by[s]['scores'][label][key] for s in subset) ==
                      overall['scores'][label][key], 'Different mark totals')
    status = result['reception']['all']
    check(status['screen_prefix'] == len(SITES) and status['ticks'] == 56533 and
          status['ticks']-status['combined_no_reception'] == result['samples']['ticks_with_reception'],
          'Missing frame or prefix checks')


def main():
    src = version()
    ref = read('policy')
    check(ref['source'] == policy.version(), 'Stale pressure policy')
    files = manifests()
    rows = []
    reception, moves = defaultdict(Counter), defaultdict(Counter)
    counts, samples = Counter(), Counter()
    for site in SITES:
        net = r.s.r.load(site)
        grid, keys = r.g.survey(r.g.p.train(site, files['prepared']), net, 'research')
        graph = r.predict.transition.Map(r.learn.load(site), net)
        materials = (net, keys, r.s.Atlas(net), grid, graph)
        for i in range(j.g.rec.N[site]):
            row, controls, signals, rates, motion = compare(site, i, files, materials)
            counts.update(controls)
            samples.update(signals)
            for name in ('all', site, 'with_pressure' if row['pressure'] else 'without_pressure'):
                reception[name].update(rates)
            for name, summary in motion.items():
                moves['policy' if name == 'masked' else name].update(summary)
            rows.append(row)
        print(site, len(rows), reception[site]['flag_changed'], flush=True)
    groups = {'all': summarize(rows)}
    for site in SITES:
        groups[site] = summarize([r0 for r0 in rows if r0['site'] == site])
    for tag, active in (('with_pressure', True), ('without_pressure', False)):
        groups[tag] = summarize([r0 for r0 in rows if r0['pressure'] == active])
    result = dict(source=src, counts=counts, samples=samples, reception=reception,
                  motion=moves, groups=groups)
    validate(result, ref)
    check(src == version() and files == manifests() and ref['source'] == policy.version(),
          'Inputs changed')
    if OUTPUT.exists():
        check(json.loads(OUTPUT.read_text('utf8')) == result, 'Changed experiment')
    else:
        with OUTPUT.open('x', encoding='utf8', newline='\n') as f:
            json.dump(result, f, allow_nan=False, indent=2)
            f.write('\n')
    print(reception['all'], groups['all']['scores']['effective'], moves, flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
