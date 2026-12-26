"""Paired, causal development replay. Never persist coordinates or sensor arrays."""
from pathlib import Path
from collections import Counter
import subprocess
import json
import numpy as np
from map_filter import evaluate as mf
from map_filter.evaluate import require, stamp, read, save
from graph_walker.dev import previous

HERE = Path(__file__).resolve().parent
ORDER = ('primary', 'seed27', 'seed28')
GROUPS = ('group0', 'group1', 'group2', 'nine')
WINDOWS = {'last2': (8, 0), 'last5': (20, 0), 'early': (20, 8)}
KINDS = ('uncovered','choice','display','missing','correct')


def pin():
    prior = read(mf.HERE / 'freeze.json')
    for k, h in prior['inputs'].items():
        require(stamp(mf.HERE / k) == h, 'Changed dependency ' + k)
    data = ('PLAN.md', 'center.mjs', 'replay.mjs', 'run.py', '../map_filter/freeze.json',
            '../map_filter/metrics.json', '../map_filter/stages.json', '../lift_inertial/run.py')
    return {k: stamp(HERE / k) for k in data}


def stream(obs, t, edges, digest):
    ticks = [dict(seconds=s) for s in t]
    for k, tag in [('accel','TotalAcceleration'),('gyro','Gyroscope'),('gravity','Gravity')]:
        s = obs.sensors[tag]
        cuts = np.searchsorted(s[:,0], t, side='right')
        for v, i, j in zip(ticks,[0,*cuts[:-1]],cuts,strict=True):
            v[k] = s[i:j].tolist()
    def replay(part):
        data = dict(edges=edges,origin=obs.origin.tolist(),heading=obs.heading,ticks=part)
        command = ['node','--v8-pool-size=1',str(HERE/'replay.mjs'),str(mf.ROOT / mf.NAME),digest]
        s = subprocess.run(command, input=json.dumps(data, allow_nan=False).encode(),
                           stdout=subprocess.PIPE, timeout=180, check=True)
        return json.loads(s.stdout)
    complete = replay(ticks)
    n = len(ticks)//2
    prefix = replay(ticks[:n])
    for k, v in complete['arms'].items():
        require(prefix['arms'][k]['trace']==v['trace'][:n], 'Changed trace prefix')
    require(prefix['diagnostics']==complete['diagnostics'][:n], 'Changed diagnostic prefix')
    return complete


def prior_window(diag, j, start, end):
    if j < start:
        return dict(short=1)
    part = diag[j-start:j-end]
    if any(v is None for v in part):
        return dict(gap=1)
    require(start-end == len(part) > 0, 'Window')
    return dict(full=1, disagree=int(any(v['width']>3 for v in part)),
                debt=int(any(v['debt']>3 for v in part)), resample=int(any(v['ess']<48 for v in part)))


def diagnose(t, y, output, groups, signals):
    diag = output['diagnostics']
    require(len(diag)==len(t), 'Trace length')
    ix = previous(t,y.time)
    arms = output['arms']
    was = True
    for i in np.flatnonzero(y.use):
        j = ix[i]
        frame = diag[j] if j >= 0 and y.time[i]-t[j] < .25+1.e-9 else None
        kind = 'missing'
        if frame:
            def dist(points):
                return np.linalg.norm(np.asarray(points, dtype=float)-y.points[i],axis=-1)
            banks = np.min(dist(frame['before']),axis=1)
            goals = dist(frame['goals'])
            visible = dist([arms['unit'+str(n)]['trace'][j] for n in range(3)])
            hit = bool(visible[0]<=5)
            kind = ('correct' if hit else 'display' if goals[0]<=5 else
                    'choice' if banks[0]<=5 else 'uncovered')
            subset = dict(otherCoverage=int(np.any(banks[1:]<=5)), otherGoal=int(np.any(goals[1:]<=5)),
                          otherHit=int(np.any(visible[1:]<=5)), bothOtherHit=int(np.all(visible[1:]<=5)),
                          centerGoal=int(dist(frame['selected'])<=5),
                          centerHit=int(dist(arms['group0']['trace'][j])<=5))
        else:
            subset = {}
            hit = False
        groups[kind].update(marks=1, **subset)
        category = ('retained' if hit else 'onset') if was else ('recovery' if hit else 'continued')
        for key, (length, end) in WINDOWS.items():
            signals[key][category].update(prior_window(diag,j,length,end))
        was = hit


def comparison(results):
    best = results['group0']['display']
    return bool(all(mf.passes(best, results[k]['display']) for k in ('unit0', 'beam'))
         and all(results['group'+str(i)]['display'][k] >= results['unit'+str(i*3)]['display'][k]
                 for i in (1,2) for k in ('hit5','ends')))


def run():
    inputs = pin()
    model, digest = mf.train()
    save(HERE/'lock.json',dict(inputs=inputs,model=digest))
    print('Frozen before development replay',digest[:12],flush=True)
    paths, edges, walks = mf.validation()
    results = {}
    ref = []
    groups = {k:Counter(marks=0) for k in KINDS}
    signals = {k:{c:Counter(full=0,short=0,gap=0,disagree=0,debt=0,resample=0)
                  for c in ('retained','onset','continued','recovery')} for k in WINDOWS}
    for i, (obs, y) in enumerate(walks,1):
        values = mf.pace.prepare(obs)
        t = values[0]
        output = stream(obs,t,edges,digest)
        v = mf.pace.speed(values,model)
        ref.append(mf.old.measure(paths,values,v,y))
        for name, arm in output['arms'].items():
            results.setdefault(name,[]).append(mf.assess(t,arm,y))
        diagnose(t,y,output,groups,signals)
        if i%8==0:
            print(i,'walks',flush=True)
    baseline = read(mf.HERE/'metrics.json')
    beam = mf.old.summarize(ref)
    require(beam == baseline['reference'], 'Beam drift')
    summary = {k:mf.summarize(rows, ref) for k, rows in results.items()}
    for i,k in enumerate(ORDER):
        require(summary['unit'+str(i)] == baseline['arms'][k], 'Control drift ' + k)
    for j,k in enumerate(GROUPS):
        # A consensus has multiple effective sample sizes. Do not invent a single one.
        s = summary[k]
        del s['display']['meanESS'], s['display']['refreshes']
        s['pairedFirst'] = mf.summarize(results[k],results['unit'+str((j%3)*3)])['paired']
    summary['beam'] = {'display':beam['display']}
    prior = read(mf.HERE/'stages.json')['stages']['5']
    for k in KINDS:
        expect = prior['displayHit' if k=='correct' else k]
        require(groups[k]['marks']==expect,'Control stage '+k)
    require(sum(x['centerHit'] for x in groups.values())==summary['group0']['display']['hit5'],
            'Consensus mismatch')
    for w in signals.values():
        count = lambda c: w[c]['short']+w[c]['full']+w[c]['gap']
        require(sum(count(c) for c in w)==1034 and count('onset')==12 and count('recovery')==10,
                'Onsets')
    require(inputs==pin(), 'Input changed')
    report = dict(lock=stamp(HERE/'lock.json'),reusedDevelopment=True,fieldVerified=False,
                  testOpened=False,adopted=False,passed=comparison(summary),groups=groups,
                  signals=signals,arms=summary)
    save(HERE/'report.json',report)
    for k, arm in summary.items():
        print(k, *[arm['display'][v] for v in ('hit3','hit5','ends','afterHit','episodes','recovered')])
    print('Candidate',report['passed'])


if __name__=='__main__':
    run()
